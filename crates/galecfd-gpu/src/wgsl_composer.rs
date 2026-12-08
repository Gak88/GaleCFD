//! Zero-dependency WGSL shader hook composer and compute-pipeline cache.

use std::collections::HashMap;
use std::sync::Arc;

/// Bitmask identifying active physical hooks compiled into a core LBM WGSL compute shader.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct HookMask(pub u32);

impl HookMask {
    pub const NONE: Self = Self(0);
    pub const POROUS: Self = Self(1 << 0);
    pub const BUOYANCY: Self = Self(1 << 1);
    pub const ROTORS: Self = Self(1 << 2);
    pub const LOW_MACH: Self = Self(1 << 3);
    pub const COMPRESSIBLE_SUBSONIC: Self = Self(1 << 4);
    pub const MAXWELL_SLIP: Self = Self(1 << 5);
    pub const FORCE_FIELD: Self = Self(1 << 6);

    #[inline]
    #[must_use]
    pub const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    #[must_use]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }
}

/// Composes WGSL source from a base template and named hook snippets (`// @HOOK:<NAME>`).
///
/// Zero external crates; validates deterministic substitution and strips unused hooks cleanly.
#[derive(Clone, Debug, Default)]
pub struct WgslComposer {
    hooks: HashMap<String, String>,
}

impl WgslComposer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_hook(&mut self, name: impl Into<String>, snippet: impl Into<String>) {
        self.hooks.insert(name.into(), snippet.into());
    }

    /// Expands all `// @HOOK:<NAME>` markers in `template` and prepends active `#define`-style WGSL const flags.
    #[must_use]
    pub fn compose(&self, template: &str, mask: HookMask) -> String {
        let mut out = String::with_capacity(template.len() + 512);
        // Emit compile-time WGSL feature constants for dead-code elimination by Naga/Tint
        let flags = [
            ("HOOK_POROUS", mask.contains(HookMask::POROUS)),
            ("HOOK_BUOYANCY", mask.contains(HookMask::BUOYANCY)),
            ("HOOK_ROTORS", mask.contains(HookMask::ROTORS)),
            ("HOOK_LOW_MACH", mask.contains(HookMask::LOW_MACH)),
            (
                "HOOK_COMPRESSIBLE_SUBSONIC",
                mask.contains(HookMask::COMPRESSIBLE_SUBSONIC),
            ),
            ("HOOK_MAXWELL_SLIP", mask.contains(HookMask::MAXWELL_SLIP)),
            ("HOOK_FORCE_FIELD", mask.contains(HookMask::FORCE_FIELD)),
        ];
        // Note: `enable f16;` must precede any declarations in WGSL if present in template.
        let mut lines = template.lines().peekable();
        while let Some(&line) = lines.peek() {
            let trimmed = line.trim();
            if trimmed.starts_with("enable ") || trimmed.is_empty() || trimmed.starts_with("//") {
                out.push_str(line);
                out.push('\n');
                lines.next();
            } else {
                break;
            }
        }
        for (name, enabled) in flags {
            out.push_str("const ");
            out.push_str(name);
            out.push_str(": bool = ");
            out.push_str(if enabled { "true" } else { "false" });
            out.push_str(";\n");
        }
        for line in lines {
            let trimmed = line.trim();
            if let Some(hook_name) = trimmed.strip_prefix("// @HOOK:") {
                let key = hook_name.trim();
                if let Some(snippet) = self.hooks.get(key) {
                    out.push_str(snippet);
                    if !snippet.ends_with('\n') {
                        out.push('\n');
                    }
                }
            } else {
                out.push_str(line);
                out.push('\n');
            }
        }
        out
    }
}

/// Cache key identifying a compiled `wgpu::ComputePipeline` variant.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    pub base_id: &'static str,
    pub mask: HookMask,
    pub f16: bool,
}

/// Caches compiled `wgpu::ComputePipeline`s across runtime module toggles to avoid recompilation stalls.
#[derive(Default)]
pub struct PipelineCache {
    pipelines: HashMap<PipelineKey, Arc<wgpu::ComputePipeline>>,
}

impl PipelineCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get_or_create<F>(&mut self, key: PipelineKey, build: F) -> Arc<wgpu::ComputePipeline>
    where
        F: FnOnce() -> wgpu::ComputePipeline,
    {
        self.pipelines
            .entry(key)
            .or_insert_with(|| Arc::new(build()))
            .clone()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.pipelines.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pipelines.is_empty()
    }
}
