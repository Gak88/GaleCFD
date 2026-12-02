// GPU trilinear probe sampler (Point Probe, Line Rake, Flux Plane) — 5 storage buffers max.

struct ProbeUniforms {
    nx: u32,
    ny: u32,
    nz: u32,
    num_points: u32,
    has_scalar: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct ProbeSampleOut {
    vel_rho: vec4<f32>,    // ux, uy, uz, rho (lattice units)
    probe_meta: vec4<f32>, // sdf, scalar_c, in_fluid (0 or 1), 0
};

@group(0) @binding(0) var<uniform> pu: ProbeUniforms;
@group(0) @binding(1) var<storage, read> macro_field: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> sdf: array<f32>;
@group(0) @binding(3) var<storage, read> scalar_field: array<f32>;
@group(0) @binding(4) var<storage, read> coords_in: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> samples_out: array<ProbeSampleOut>;

fn idx3(x: i32, y: i32, z: i32) -> u32 {
    let cx = u32(clamp(x, 0, i32(pu.nx) - 1));
    let cy = u32(clamp(y, 0, i32(pu.ny) - 1));
    let cz = u32(clamp(z, 0, i32(pu.nz) - 1));
    return cx + pu.nx * (cy + pu.ny * cz);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= pu.num_points {
        return;
    }
    let pos = coords_in[i].xyz;
    let x0 = i32(floor(pos.x));
    let y0 = i32(floor(pos.y));
    let z0 = i32(floor(pos.z));
    let tx = clamp(pos.x - f32(x0), 0.0, 1.0);
    let ty = clamp(pos.y - f32(y0), 0.0, 1.0);
    let tz = clamp(pos.z - f32(z0), 0.0, 1.0);

    var sum_w = 0.0;
    var sum_vr = vec4<f32>(0.0);
    var sum_c = 0.0;
    var sum_sdf = 0.0;

    for (var dz = 0; dz <= 1; dz = dz + 1) {
        let wz = select(1.0 - tz, tz, dz == 1);
        for (var dy = 0; dy <= 1; dy = dy + 1) {
            let wy = select(1.0 - ty, ty, dy == 1);
            for (var dx = 0; dx <= 1; dx = dx + 1) {
                let wx = select(1.0 - tx, tx, dx == 1);
                let w = wx * wy * wz;
                let id = idx3(x0 + dx, y0 + dy, z0 + dz);
                let d = sdf[id];
                sum_sdf = sum_sdf + w * d;
                if d >= 0.0 {
                    sum_w = sum_w + w;
                    sum_vr = sum_vr + w * macro_field[id];
                    if pu.has_scalar != 0u {
                        sum_c = sum_c + w * scalar_field[id];
                    }
                }
            }
        }
    }

    var vr = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    var c_val = 0.0;
    var in_fluid = 0.0;
    if sum_sdf >= 0.0 && sum_w > 1.0e-5 {
        vr = sum_vr / sum_w;
        c_val = sum_c / sum_w;
        in_fluid = 1.0;
    }

    samples_out[i] = ProbeSampleOut(vr, vec4<f32>(sum_sdf, c_val, in_fluid, 0.0));
}
