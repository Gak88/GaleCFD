//! Declarative 3D overlay renderer and `VisualFieldDesc` colormap bridge.
//!
//! Enables any Layer-2 `PhysicsModule` (`internal`, `transport`, `thermal`, `multiphase`,
//! `rotors`, `rarefied`, ...) to render arbitrary 3D engineering overlays (`WireBox`,
//! `DiskArrow`, `PlaneQuad`, `LineSegment`, `PointMarker`) and scalar fields from
//! [`galecfd_gpu::SimulationWorld`] with **zero** direct crate coupling to `galecfd-render`.

use bytemuck::{Pod, Zeroable};
use galecfd_gpu::{FieldColormapHint, OverlayPrimitive};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

use crate::Colormap;

const SHADER_OVERLAY: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
};
@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
};
struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.clip_pos = u.view_proj * vec4<f32>(in.pos, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return in.color;
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct OverlayVertex {
    pub pos: [f32; 3],
    pub color: [f32; 4],
}

/// Maps a module-supplied [`FieldColormapHint`] to [`Colormap`].
#[must_use]
pub fn colormap_from_hint(hint: FieldColormapHint) -> Colormap {
    match hint {
        FieldColormapHint::Turbo => Colormap::Turbo,
        FieldColormapHint::Viridis => Colormap::Viridis,
        FieldColormapHint::Coolwarm => Colormap::Coolwarm,
        FieldColormapHint::Inferno => Colormap::Inferno,
    }
}

/// Converts normalized domain coordinates `[0, 1]^3` into scene world space matching `WireframeRenderer`.
#[inline]
#[must_use]
pub fn norm_to_world(p: [f32; 3], dims: [u32; 3]) -> Vec3 {
    let nx = dims[0].max(1) as f32;
    let ny = dims[1].max(1) as f32;
    let nz = dims[2].max(1) as f32;
    let hx = 0.5 * nx / ny;
    let hy = 0.5;
    let hz = 0.5 * nz / ny;
    Vec3::new(
        (2.0 * p[0] - 1.0) * hx,
        (2.0 * p[1] - 1.0) * hy,
        (2.0 * p[2] - 1.0) * hz,
    )
}

/// Builds orthonormal basis `(u, v)` perpendicular to unit normal `n`.
fn ortho_basis(normal: [f32; 3]) -> (Vec3, Vec3, Vec3) {
    let n = Vec3::from_array(normal).normalize_or_zero();
    let n = if n.length_squared() < 1e-6 {
        Vec3::X
    } else {
        n
    };
    let helper = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let u = n.cross(helper).normalize();
    let v = n.cross(u).normalize();
    (n, u, v)
}

/// Tessellates a slice of declarative [`OverlayPrimitive`]s into `LineList` vertices.
#[must_use]
pub fn tessellate_overlays(primitives: &[OverlayPrimitive], dims: [u32; 3]) -> Vec<OverlayVertex> {
    let mut verts = Vec::new();
    let mut push_line = |a: Vec3, b: Vec3, color: [f32; 4]| {
        verts.push(OverlayVertex {
            pos: a.to_array(),
            color,
        });
        verts.push(OverlayVertex {
            pos: b.to_array(),
            color,
        });
    };

    for prim in primitives {
        match *prim {
            OverlayPrimitive::WireBox {
                min_norm,
                max_norm,
                color_rgba,
            } => {
                let lo = norm_to_world(min_norm, dims);
                let hi = norm_to_world(max_norm, dims);
                let c = [
                    Vec3::new(lo.x, lo.y, lo.z),
                    Vec3::new(hi.x, lo.y, lo.z),
                    Vec3::new(hi.x, hi.y, lo.z),
                    Vec3::new(lo.x, hi.y, lo.z),
                    Vec3::new(lo.x, lo.y, hi.z),
                    Vec3::new(hi.x, lo.y, hi.z),
                    Vec3::new(hi.x, hi.y, hi.z),
                    Vec3::new(lo.x, hi.y, hi.z),
                ];
                for &(i, j) in &[
                    (0, 1),
                    (1, 2),
                    (2, 3),
                    (3, 0),
                    (4, 5),
                    (5, 6),
                    (6, 7),
                    (7, 4),
                    (0, 4),
                    (1, 5),
                    (2, 6),
                    (3, 7),
                ] {
                    push_line(c[i], c[j], color_rgba);
                }
            }
            OverlayPrimitive::DiskArrow {
                center_norm,
                normal,
                radius_norm,
                color_rgba,
            } => {
                let center = norm_to_world(center_norm, dims);
                let (n, u, v) = ortho_basis(normal);
                let r = radius_norm.max(0.01);
                let segs = 16usize;
                for s in 0..segs {
                    let a0 = (s as f32) * std::f32::consts::TAU / (segs as f32);
                    let a1 = ((s + 1) as f32) * std::f32::consts::TAU / (segs as f32);
                    let p0 = center + (u * a0.cos() + v * a0.sin()) * r;
                    let p1 = center + (u * a1.cos() + v * a1.sin()) * r;
                    push_line(p0, p1, color_rgba);
                }
                // Flow direction arrow + arrowhead
                let tip = center + n * (r * 1.4);
                let base = center - n * (r * 0.4);
                push_line(base, tip, color_rgba);
                let head_base = center + n * (r * 1.0);
                push_line(tip, head_base + u * (r * 0.3), color_rgba);
                push_line(tip, head_base - u * (r * 0.3), color_rgba);
                push_line(tip, head_base + v * (r * 0.3), color_rgba);
                push_line(tip, head_base - v * (r * 0.3), color_rgba);
            }
            OverlayPrimitive::PlaneQuad {
                center_norm,
                normal,
                span_u,
                span_v,
                color_rgba,
            } => {
                let center = norm_to_world(center_norm, dims);
                let (_n, u, v) = ortho_basis(normal);
                let hu = 0.5 * span_u.max(0.02);
                let hv = 0.5 * span_v.max(0.02);
                let p0 = center - u * hu - v * hv;
                let p1 = center + u * hu - v * hv;
                let p2 = center + u * hu + v * hv;
                let p3 = center - u * hu + v * hv;
                push_line(p0, p1, color_rgba);
                push_line(p1, p2, color_rgba);
                push_line(p2, p3, color_rgba);
                push_line(p3, p0, color_rgba);
                let diag_color = [
                    color_rgba[0],
                    color_rgba[1],
                    color_rgba[2],
                    color_rgba[3] * 0.45,
                ];
                push_line(p0, p2, diag_color);
                push_line(p1, p3, diag_color);
            }
            OverlayPrimitive::LineSegment {
                start_norm,
                end_norm,
                color_rgba,
            } => {
                push_line(
                    norm_to_world(start_norm, dims),
                    norm_to_world(end_norm, dims),
                    color_rgba,
                );
            }
            OverlayPrimitive::PointMarker {
                pos_norm,
                radius_norm,
                color_rgba,
            } => {
                let c = norm_to_world(pos_norm, dims);
                let r = radius_norm.max(0.01);
                push_line(c - Vec3::X * r, c + Vec3::X * r, color_rgba);
                push_line(c - Vec3::Y * r, c + Vec3::Y * r, color_rgba);
                push_line(c - Vec3::Z * r, c + Vec3::Z * r, color_rgba);
            }
        }
    }

    verts
}

/// GPU renderer for declarative [`OverlayPrimitive`] batches emitted by active physics modules.
pub struct OverlayRenderer {
    pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    vertex_buffer: Option<wgpu::Buffer>,
    vertex_count: u32,
}

impl OverlayRenderer {
    #[must_use]
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("overlay.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADER_OVERLAY.into()),
        });
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("overlay-uniforms"),
            contents: bytemuck::bytes_of(&Mat4::IDENTITY.to_cols_array_2d()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("overlay-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("overlay-bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("overlay-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("overlay-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<OverlayVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x4],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        Self {
            pipeline,
            uniform_buffer,
            bind_group,
            vertex_buffer: None,
            vertex_count: 0,
        }
    }

    /// Uploads a new set of declarative overlay primitives to GPU vertex memory.
    pub fn upload_overlays(
        &mut self,
        device: &wgpu::Device,
        primitives: &[OverlayPrimitive],
        dims: [u32; 3],
    ) {
        let verts = tessellate_overlays(primitives, dims);
        if verts.is_empty() {
            self.vertex_buffer = None;
            self.vertex_count = 0;
            return;
        }
        self.vertex_count = verts.len() as u32;
        self.vertex_buffer = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("overlay-verts"),
                contents: bytemuck::cast_slice(&verts),
                usage: wgpu::BufferUsages::VERTEX,
            }),
        );
    }

    #[must_use]
    pub fn vertex_count(&self) -> u32 {
        self.vertex_count
    }

    pub fn render<'a>(
        &'a self,
        queue: &wgpu::Queue,
        rpass: &mut wgpu::RenderPass<'a>,
        view_proj: Mat4,
    ) {
        let Some(vb) = &self.vertex_buffer else {
            return;
        };
        if self.vertex_count == 0 {
            return;
        }
        queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::bytes_of(&view_proj.to_cols_array_2d()),
        );
        rpass.set_pipeline(&self.pipeline);
        rpass.set_bind_group(0, &self.bind_group, &[]);
        rpass.set_vertex_buffer(0, vb.slice(..));
        rpass.draw(0..self.vertex_count, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tessellates_all_five_overlay_primitives() {
        let prims = vec![
            OverlayPrimitive::WireBox {
                min_norm: [0.2, 0.2, 0.2],
                max_norm: [0.8, 0.8, 0.8],
                color_rgba: [1.0, 0.8, 0.2, 0.9],
            },
            OverlayPrimitive::DiskArrow {
                center_norm: [0.1, 0.5, 0.5],
                normal: [1.0, 0.0, 0.0],
                radius_norm: 0.08,
                color_rgba: [0.2, 0.9, 0.4, 0.9],
            },
            OverlayPrimitive::PlaneQuad {
                center_norm: [0.5, 0.5, 0.5],
                normal: [1.0, 0.0, 0.0],
                span_u: 0.4,
                span_v: 0.4,
                color_rgba: [0.2, 0.8, 1.0, 0.8],
            },
            OverlayPrimitive::LineSegment {
                start_norm: [0.3, 0.2, 0.5],
                end_norm: [0.3, 0.8, 0.5],
                color_rgba: [0.9, 0.4, 1.0, 0.9],
            },
            OverlayPrimitive::PointMarker {
                pos_norm: [0.5, 0.5, 0.5],
                radius_norm: 0.02,
                color_rgba: [1.0, 0.5, 0.2, 1.0],
            },
        ];
        let verts = tessellate_overlays(&prims, [128, 64, 64]);
        // 12*2 (box) + (16+5)*2 (disk+arrow) + 6*2 (plane) + 1*2 (line) + 3*2 (point) = 86 verts
        assert_eq!(verts.len(), 86);
        assert!(verts
            .iter()
            .all(|v| v.pos.iter().all(|x| x.is_finite()) && v.color.iter().all(|c| c.is_finite())));
    }
}
