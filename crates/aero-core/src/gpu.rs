//! Shared `wgpu` device, queue, and GPU capability negotiation for native and WebGPU targets.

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
        let single_split_bytes = 2_076_180_480_u64; // 10 * 768 * 384 * 352 * 2 bytes (F16)
        self.has_shader_f16
            && u64::from(self.limits.max_storage_buffer_binding_size) >= single_split_bytes
            && self.limits.max_buffer_size >= single_split_bytes
    }

    /// Checks whether a storage buffer of `bytes` fits within device binding and buffer caps.
    pub fn ensure_storage_binding_fits(&self, bytes: u64) -> Result<(), GpuError> {
        let storage_lim = u64::from(self.limits.max_storage_buffer_binding_size);
        let buf_lim = self.limits.max_buffer_size;
        let limit = storage_lim.min(buf_lim);
        if bytes > limit {
            return Err(GpuError::BufferLimitExceeded {
                requested_bytes: bytes,
                limit_bytes: limit,
            });
        }
        Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn probe_shader_f16_support() {
        let gpu = GpuContext::new_headless_blocking().expect("GPU");
        println!("GPU_PROBE has_shader_f16={}", gpu.has_shader_f16);
        if gpu.has_shader_f16 {
            let src = "enable f16;\n@group(0) @binding(0) var<storage, read_write> buf: array<f16>;\n@compute @workgroup_size(64,1,1) fn main(@builtin(global_invocation_id) gid: vec3<u32>) { let x = f32(buf[gid.x]); buf[gid.x] = f16(x + 1.0); }\n";
            let _sm = gpu
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("f16-probe"),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                });
            println!("GPU_PROBE_F16_MODULE_COMPILED=true");
        }
    }
}
