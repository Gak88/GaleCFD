//! Deterministic 6-phase scheduler with topological ordering on `PhysicsModule::depends_on()`.

use crate::context::{GpuContext, GpuError};
use crate::module::{ExecutionPhase, PhysicsModule};
use crate::world::SimulationWorld;
use std::collections::{BTreeMap, BTreeSet};

/// Deterministic topological scheduler over registered [`PhysicsModule`] instances.
///
/// Guarantees identical execution order regardless of the order modules are enabled in UI or CLI.
#[derive(Default)]
pub struct PhaseScheduler {
    modules: Vec<Box<dyn PhysicsModule>>,
    ordered_indices: Vec<usize>,
    dirty: bool,
}

impl PhaseScheduler {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a module (replaces any existing module with the same `id()`).
    pub fn register(&mut self, module: Box<dyn PhysicsModule>) {
        let id = module.id();
        if let Some(pos) = self.modules.iter().position(|m| m.id() == id) {
            self.modules[pos] = module;
        } else {
            self.modules.push(module);
        }
        self.dirty = true;
    }

    /// Computes and validates deterministic topological ordering (Kahn's algorithm + lexical tie-break).
    pub fn rebuild_schedule(&mut self) -> Result<&[usize], GpuError> {
        let n = self.modules.len();
        let mut id_to_idx: BTreeMap<&'static str, usize> = BTreeMap::new();
        for (i, m) in self.modules.iter().enumerate() {
            id_to_idx.insert(m.id(), i);
        }

        let mut in_deg = vec![0usize; n];
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];

        for (i, m) in self.modules.iter().enumerate() {
            for &dep in m.depends_on() {
                if let Some(&dep_idx) = id_to_idx.get(dep) {
                    if dep_idx == i {
                        return Err(GpuError::Scheduler(format!(
                            "Module `{}` cannot depend on itself",
                            m.id()
                        )));
                    }
                    adj[dep_idx].push(i);
                    in_deg[i] += 1;
                }
            }
        }

        // BTreeSet ordered by (id, idx) guarantees insertion-order-independent determinism.
        let mut ready: BTreeSet<(&'static str, usize)> = BTreeSet::new();
        for (i, &deg) in in_deg.iter().enumerate() {
            if deg == 0 {
                ready.insert((self.modules[i].id(), i));
            }
        }

        let mut order = Vec::with_capacity(n);
        while let Some((_, u)) = ready.pop_first() {
            order.push(u);
            for &v in &adj[u] {
                in_deg[v] -= 1;
                if in_deg[v] == 0 {
                    ready.insert((self.modules[v].id(), v));
                }
            }
        }

        if order.len() != n {
            let stuck: Vec<&str> = in_deg
                .iter()
                .enumerate()
                .filter(|&(_, &d)| d > 0)
                .map(|(i, _)| self.modules[i].id())
                .collect();
            return Err(GpuError::Scheduler(format!(
                "Dependency cycle detected among modules: {stuck:?}"
            )));
        }

        self.ordered_indices = order;
        self.dirty = false;
        Ok(&self.ordered_indices)
    }

    /// Returns the deterministic module ID execution order (rebuilding schedule if needed).
    pub fn execution_order_ids(&mut self) -> Result<Vec<&'static str>, GpuError> {
        if self.dirty {
            self.rebuild_schedule()?;
        }
        Ok(self
            .ordered_indices
            .iter()
            .map(|&i| self.modules[i].id())
            .collect())
    }

    /// Activates a registered module by ID (verifying its dependencies are active first).
    pub fn activate_module(
        &mut self,
        id: &str,
        gpu: &GpuContext,
        world: &mut SimulationWorld,
    ) -> Result<(), GpuError> {
        if self.dirty {
            self.rebuild_schedule()?;
        }
        let idx = self
            .modules
            .iter()
            .position(|m| m.id() == id)
            .ok_or_else(|| GpuError::Scheduler(format!("Unknown module `{id}`")))?;
        let deps = self.modules[idx].depends_on();
        for &dep in deps {
            let dep_active = self
                .modules
                .iter()
                .find(|m| m.id() == dep)
                .is_some_and(|m| m.is_active());
            if !dep_active {
                return Err(GpuError::Scheduler(format!(
                    "Module `{id}` requires dependency `{dep}` to be active first"
                )));
            }
        }
        if !self.modules[idx].is_active() {
            self.modules[idx].init_buffers(gpu, world)?;
        }
        Ok(())
    }

    /// Deactivates a module and releases 100% of its GPU buffers.
    pub fn deactivate_module(&mut self, id: &str, world: &mut SimulationWorld) {
        if let Some(m) = self.modules.iter_mut().find(|m| m.id() == id) {
            if m.is_active() {
                m.release_buffers(world);
            }
        }
    }

    /// Executes one full 6-phase step across all active modules in deterministic topological order.
    pub fn execute_step(
        &mut self,
        gpu: &GpuContext,
        world: &mut SimulationWorld,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), GpuError> {
        if self.dirty {
            self.rebuild_schedule()?;
        }
        for &phase in ExecutionPhase::ALL {
            for &idx in &self.ordered_indices {
                let m = &mut self.modules[idx];
                if m.is_active() && m.phases().contains(&phase) {
                    m.execute_phase(phase, gpu, world, encoder)?;
                }
            }
        }
        world.step += 1;
        Ok(())
    }

    /// Total live VRAM across all currently active modules.
    #[must_use]
    pub fn total_module_vram_bytes(&self) -> u64 {
        self.modules.iter().map(|m| m.live_vram_bytes()).sum()
    }

    #[must_use]
    pub fn modules(&self) -> &[Box<dyn PhysicsModule>] {
        &self.modules
    }
}
