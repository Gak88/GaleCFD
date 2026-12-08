//! Shared `wgpu` device, queue, and GPU capability negotiation for native and WebGPU targets.

use galecfd_project::GridPreset;
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("No suitable GPU adapter found (ensure Vulkan/Metal/DX12 or WebGPU is available)")]
    NoAdapter,
    #[error("Failed to create GPU device: {0}")]
    RequestDevice(#[from] wgpu::RequestDeviceError),
    #[error("GPU buffer creation failed or exceeded device limit ({requested_bytes} bytes > {limit_bytes} bytes)")]
    BufferLimitExceeded {
        requested_bytes: u64,
        limit_bytes: u64,
    },
    #[error("Invalid solver configuration or buffer input: {0}")]
    Validation(String),
    #[error("GPU buffer mapping failed: {0}")]
    BufferMap(String),
    #[error("GPU device poll error: {0}")]
    Poll(String),
    #[error("Module scheduling or dependency cycle error: {0}")]
    Scheduler(String),
}

/// Pre-flight check result returned before allocating a physics module's GPU buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreFlightCheck {
    pub fits: bool,
    pub requested_bytes: u64,
    pub total_projected_bytes: u64,
    pub binding_limit_bytes: u64,
    pub budget_bytes: u64,
    pub suggested_grid: Option<GridPreset>,
    pub reason: Option<String>,
}

/// Holds the active `wgpu` instance, adapter metadata, device, and queue.
#[derive(Clone)]
pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub adapter_info: wgpu::AdapterInfo,
    pub limits: wgpu::Limits,
    pub has_shader_f16: bool,
}

impl GpuContext {
    /// Creates a headless GPU context without any window surface (for CLI, tests, and validation).
    pub async fn new_headless() -> Result<Self, GpuError> {
        let instance = Self::create_instance();
        Self::from_instance_and_surface(instance, None).await
    }

    /// Creates a `wgpu::Instance` configured appropriately for the active platform.
    #[must_use]
    pub fn create_instance() -> wgpu::Instance {
        #[cfg(target_arch = "wasm32")]
        let desc = wgpu::InstanceDescriptor {
            backends: wgpu::Backends::BROWSER_WEBGPU,
            ..Default::default()
        };
        #[cfg(not(target_arch = "wasm32"))]
        let desc = wgpu::InstanceDescriptor::from_env_or_default();

        wgpu::Instance::new(&desc)
    }

    /// Requests a GPU adapter and device, optionally compatible with a presentation surface.
    pub async fn from_instance_and_surface(
        instance: wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<Self, GpuError> {
        let attempts = [
            wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface,
                force_fallback_adapter: false,
            },
            wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::None,
                compatible_surface,
                force_fallback_adapter: false,
            },
            wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::None,
                compatible_surface,
                force_fallback_adapter: true,
            },
        ];

        let mut adapter_opt = None;
        for (idx, opts) in attempts.iter().enumerate() {
            match instance.request_adapter(opts).await {
                Ok(a) => {
                    adapter_opt = Some(a);
                    break;
                }
                Err(e) => {
                    log::warn!("GPU adapter request attempt {} failed: {e}", idx + 1);
                }
            }
        }
        let adapter = adapter_opt.ok_or(GpuError::NoAdapter)?;

        let adapter_info = adapter.get_info();
        let adapter_limits = adapter.limits();
        let adapter_features = adapter.features();
        let has_shader_f16 = adapter_features.contains(wgpu::Features::SHADER_F16);
        let required_features = if has_shader_f16 {
            wgpu::Features::SHADER_F16
        } else {
            wgpu::Features::empty()
        };

        let required_limits = adapter_limits.clone();

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("galecfd-device"),
                required_features,
                required_limits,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await?;

        let limits = device.limits();
        log::info!(
            "GPU initialized: {} ({:?}), f16={}, max_storage={} MiB, max_buffer={} MiB",
            adapter_info.name,
            adapter_info.backend,
            has_shader_f16,
            limits.max_storage_buffer_binding_size / (1024 * 1024),
            limits.max_buffer_size / (1024 * 1024)
        );

        Ok(Self {
            instance,
            adapter,
            device: Arc::new(device),
            queue: Arc::new(queue),
            adapter_info,
            limits,
            has_shader_f16,
        })
    }

    /// Blocking convenience constructor for native CLI and tests.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_headless_blocking() -> Result<Self, GpuError> {
        pollster::block_on(Self::new_headless())
    }

    /// Checks whether this GPU supports `Ultra+` (`768×384×352 F16 = 103.8M` cells) split storage.
    #[must_use]
    pub fn supports_ultra_plus(&self) -> bool {
        let single_split_bytes = 2_076_180_480_u64;
        self.has_shader_f16
            && u64::from(self.limits.max_storage_buffer_binding_size) >= single_split_bytes
            && self.limits.max_buffer_size >= single_split_bytes
    }

    /// Maximum single storage-buffer binding size in bytes supported by this device.
    #[must_use]
    pub fn max_binding_bytes(&self) -> u64 {
        u64::from(self.limits.max_storage_buffer_binding_size).min(self.limits.max_buffer_size)
    }

    /// Conservative total VRAM budget heuristic based on device buffer caps and platform.
    #[must_use]
    pub fn vram_budget_bytes(&self) -> u64 {
        if cfg!(target_arch = "wasm32") {
            self.max_binding_bytes()
                .saturating_mul(2)
                .min(1_024 * 1024 * 1024)
        } else {
            self.limits.max_buffer_size.min(8_u64 * 1024 * 1024 * 1024)
        }
    }

    /// Checks whether a storage buffer of `bytes` fits within device binding and buffer caps.
    pub fn ensure_storage_binding_fits(&self, bytes: u64) -> Result<(), GpuError> {
        let limit = self.max_binding_bytes();
        if bytes > limit {
            return Err(GpuError::BufferLimitExceeded {
                requested_bytes: bytes,
                limit_bytes: limit,
            });
        }
        Ok(())
    }

    /// Evaluates whether a module allocation of `requested_bytes` fits alongside `current_vram_bytes`,
    /// recommending a lower [`GridPreset`] when limits would be exceeded.
    #[must_use]
    pub fn preflight_module_vram(
        &self,
        current_grid: GridPreset,
        current_vram_bytes: u64,
        requested_bytes: u64,
        largest_single_buffer_bytes: u64,
    ) -> PreFlightCheck {
        preflight_check_with_limits(
            current_grid,
            current_vram_bytes,
            requested_bytes,
            largest_single_buffer_bytes,
            self.max_binding_bytes(),
            self.vram_budget_bytes(),
        )
    }

    /// Reads back a `MAP_READ` buffer synchronously on native targets.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_buffer_blocking<T: bytemuck::Pod>(
        &self,
        staging: &wgpu::Buffer,
        len: usize,
    ) -> Result<Vec<T>, GpuError> {
        let byte_len = (len * std::mem::size_of::<T>()) as u64;
        let slice = staging.slice(..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|e| GpuError::Poll(e.to_string()))?;

        match rx.recv() {
            Ok(Ok(())) => {
                let data = slice.get_mapped_range();
                let out: Vec<T> = bytemuck::cast_slice(&data).to_vec();
                drop(data);
                staging.unmap();
                Ok(out)
            }
            Ok(Err(e)) => Err(GpuError::BufferMap(e.to_string())),
            Err(e) => Err(GpuError::BufferMap(e.to_string())),
        }
    }
}

/// Pure-CPU helper evaluating binding & VRAM budget constraints (directly unit-testable without GPU).
#[must_use]
pub fn preflight_check_with_limits(
    current_grid: GridPreset,
    current_vram_bytes: u64,
    requested_bytes: u64,
    largest_single_buffer_bytes: u64,
    binding_limit_bytes: u64,
    budget_bytes: u64,
) -> PreFlightCheck {
    let total_projected_bytes = current_vram_bytes.saturating_add(requested_bytes);
    if largest_single_buffer_bytes > binding_limit_bytes {
        let suggested = lower_grid_preset(current_grid);
        return PreFlightCheck {
            fits: false,
            requested_bytes,
            total_projected_bytes,
            binding_limit_bytes,
            budget_bytes,
            suggested_grid: suggested,
            reason: Some(format!(
                "Buffer requires {:.1} MiB > device max storage binding ({:.1} MiB)",
                largest_single_buffer_bytes as f64 / (1024.0 * 1024.0),
                binding_limit_bytes as f64 / (1024.0 * 1024.0)
            )),
        };
    }
    if total_projected_bytes > budget_bytes {
        let suggested = lower_grid_preset(current_grid);
        return PreFlightCheck {
            fits: false,
            requested_bytes,
            total_projected_bytes,
            binding_limit_bytes,
            budget_bytes,
            suggested_grid: suggested,
            reason: Some(format!(
                "Projected VRAM {:.1} MiB exceeds budget {:.1} MiB",
                total_projected_bytes as f64 / (1024.0 * 1024.0),
                budget_bytes as f64 / (1024.0 * 1024.0)
            )),
        };
    }
    PreFlightCheck {
        fits: true,
        requested_bytes,
        total_projected_bytes,
        binding_limit_bytes,
        budget_bytes,
        suggested_grid: None,
        reason: None,
    }
}

/// Steps down a [`GridPreset`] by one resolution tier for "Lower grid & enable" recovery.
#[must_use]
pub const fn lower_grid_preset(grid: GridPreset) -> Option<GridPreset> {
    match grid {
        GridPreset::UltraPlus => Some(GridPreset::Ultra),
        GridPreset::Ultra => Some(GridPreset::High),
        GridPreset::High => Some(GridPreset::Default),
        GridPreset::Default => Some(GridPreset::Fast),
        GridPreset::Fast => None,
        GridPreset::Custom(nx, ny, nz) => {
            if nx > 128 || ny > 64 || nz > 64 {
                Some(GridPreset::Fast)
            } else {
                None
            }
        }
    }
}
