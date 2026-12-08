//! Offscreen GPU render target and PNG screenshot export.

#[cfg(not(target_arch = "wasm32"))]
use galecfd_gpu::GpuContext;
use galecfd_gpu::GpuError;
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("GPU error during rendering: {0}")]
    Gpu(#[from] GpuError),
    #[error("Failed to write PNG file: {0}")]
    PngIo(#[from] std::io::Error),
    #[error("PNG encoding error: {0}")]
    PngEncode(#[from] png::EncodingError),
    #[cfg(not(target_arch = "wasm32"))]
    #[error("GIF encoding error: {0}")]
    GifEncode(#[from] gif::EncodingError),
}

pub struct OffscreenTarget {
    pub width: u32,
    pub height: u32,
    pub color_format: wgpu::TextureFormat,
    pub color_texture: wgpu::Texture,
    pub color_view: wgpu::TextureView,
    pub depth_texture: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    padded_bytes_per_row: u32,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    readback_buffer: wgpu::Buffer,
}

impl OffscreenTarget {
    #[must_use]
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let color_format = wgpu::TextureFormat::Rgba8Unorm;

        let color_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen-color"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: color_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen-depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let unpadded = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded.div_ceil(align) * align;

        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("offscreen-readback"),
            size: u64::from(padded_bytes_per_row) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            width,
            height,
            color_format,
            color_texture,
            color_view,
            depth_texture,
            depth_view,
            padded_bytes_per_row,
            readback_buffer,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_rgba_blocking(&self, gpu: &GpuContext) -> Result<Vec<u8>, RenderError> {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("offscreen-copy"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.color_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        gpu.queue.submit(Some(encoder.finish()));

        let total_padded = (self.padded_bytes_per_row * self.height) as usize;
        let padded = gpu.read_buffer_blocking::<u8>(&self.readback_buffer, total_padded)?;

        let row_bytes = (self.width * 4) as usize;
        let stride = self.padded_bytes_per_row as usize;
        let mut rgba = Vec::with_capacity(row_bytes * self.height as usize);
        for y in 0..self.height as usize {
            let start = y * stride;
            rgba.extend_from_slice(&padded[start..start + row_bytes]);
        }
        Ok(rgba)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn save_png_blocking(&self, gpu: &GpuContext, path: &Path) -> Result<(), RenderError> {
        let rgba = self.read_rgba_blocking(gpu)?;
        save_rgba_png(path, self.width, self.height, &rgba)
    }
}

/// Encodes an `RGBA8` image buffer directly to a PNG file, creating parent directories if needed.
pub fn save_rgba_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), RenderError> {
    if width == 0 || height == 0 || rgba.len() < (width as usize) * (height as usize) * 4 {
        return Err(RenderError::PngIo(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Invalid PNG dimensions or truncated RGBA buffer",
        )));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let file = std::fs::File::create(path)?;
    let w = std::io::BufWriter::new(file);
    let mut encoder = png::Encoder::new(w, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(rgba)?;
    Ok(())
}

/// Streaming animated GIF writer that quantizes and encodes `RGBA8` frames on native targets.
#[cfg(not(target_arch = "wasm32"))]
pub struct GifRecorder {
    encoder: gif::Encoder<std::io::BufWriter<std::fs::File>>,
    width: u16,
    height: u16,
    delay_cs: u16,
    frame_count: u32,
    path: std::path::PathBuf,
}

#[cfg(not(target_arch = "wasm32"))]
impl GifRecorder {
    /// Creates a new looping GIF file at `path` for fixed-size frames played back at `fps`.
    pub fn create(
        path: impl Into<std::path::PathBuf>,
        width: u32,
        height: u32,
        fps: u32,
    ) -> Result<Self, RenderError> {
        let width_u16 = u16::try_from(width)
            .ok()
            .filter(|&w| w > 0)
            .ok_or_else(|| {
                RenderError::PngIo(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "Invalid GIF width (must be in 1..=65535)",
                ))
            })?;
        let height_u16 = u16::try_from(height)
            .ok()
            .filter(|&h| h > 0)
            .ok_or_else(|| {
                RenderError::PngIo(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "Invalid GIF height (must be in 1..=65535)",
                ))
            })?;

        let path = path.into();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = std::fs::File::create(&path)?;
        let writer = std::io::BufWriter::new(file);
        let mut encoder = gif::Encoder::new(writer, width_u16, height_u16, &[])?;
        encoder.set_repeat(gif::Repeat::Infinite)?;
        let delay_cs = 100u32.div_ceil(fps.clamp(1, 50)).clamp(2, 100) as u16;
        Ok(Self {
            encoder,
            width: width_u16,
            height: height_u16,
            delay_cs,
            frame_count: 0,
            path,
        })
    }

    /// Quantizes and writes a single opaque `RGBA8` frame matching the recorder dimensions.
    pub fn push_rgba_frame(&mut self, rgba: &mut [u8]) -> Result<(), RenderError> {
        let expected = usize::from(self.width) * usize::from(self.height) * 4;
        if rgba.len() != expected {
            return Err(RenderError::PngIo(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "Invalid GIF frame buffer length: expected {expected}, got {}",
                    rgba.len()
                ),
            )));
        }
        // Force full alpha so rendered frames never develop accidental GIF 1-bit transparency holes.
        for px in rgba.as_chunks_mut::<4>().0 {
            px[3] = 0xFF;
        }
        let mut frame = gif::Frame::from_rgba_speed(self.width, self.height, rgba, 10);
        frame.delay = self.delay_cs;
        frame.dispose = gif::DisposalMethod::Keep;
        self.encoder.write_frame(&frame)?;
        self.frame_count += 1;
        Ok(())
    }

    #[must_use]
    pub fn frame_count(&self) -> u32 {
        self.frame_count
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Finalizes the GIF trailer, flushes buffered bytes to disk, and returns `(path, frame_count)`.
    pub fn finish(self) -> Result<(std::path::PathBuf, u32), RenderError> {
        use std::io::Write as _;
        let frame_count = self.frame_count;
        let path = self.path;
        let mut writer = self.encoder.into_inner()?;
        writer.flush()?;
        Ok((path, frame_count))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::GifRecorder;

    #[test]
    fn test_gif_recorder_writes_valid_gif89a() {
        let path = std::env::temp_dir().join(format!(
            "galecfd_gif_recorder_test_{}.gif",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);

        let mut rec = GifRecorder::create(&path, 16, 16, 15).expect("create GIF recorder");
        let mut frame1 = vec![0u8; 16 * 16 * 4];
        for (idx, px) in frame1.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            px[0] = (idx % 255) as u8;
            px[1] = 80;
            px[2] = 200;
            px[3] = 255;
        }
        let mut frame2 = vec![0u8; 16 * 16 * 4];
        for (idx, px) in frame2.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            px[0] = 40;
            px[1] = (idx % 255) as u8;
            px[2] = 240;
            px[3] = 255;
        }
        rec.push_rgba_frame(&mut frame1).expect("push frame 1");
        rec.push_rgba_frame(&mut frame2).expect("push frame 2");
        assert_eq!(rec.frame_count(), 2);

        let (out_path, frames) = rec.finish().expect("finish GIF recorder");
        assert_eq!(out_path, path);
        assert_eq!(frames, 2);

        let bytes = std::fs::read(&path).expect("read written GIF");
        assert!(
            bytes.len() > 64,
            "GIF output unexpectedly small: {}",
            bytes.len()
        );
        assert!(bytes.starts_with(b"GIF89a"), "missing GIF89a header");
        let _ = std::fs::remove_file(&path);
    }
}
