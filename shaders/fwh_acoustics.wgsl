// GPU Curle / Farassat 1A FW-H Aeroacoustics Retarded-Time Integrator (v1.6)
// Evaluates far-field and mid-field acoustic pressure p'(x_m, t) across virtual microphones
// from recorded solid/permeable surface pressure p_s(tau) and time derivative dp_s/dtau
// with exact sub-step linear interpolation at retarded time tau = t - r / c0.
// Strictly 4 storage buffers (<= 8 WebGPU guaranteed minimum).

struct FwhUniforms {
    num_panels: u32,
    num_mics: u32,
    num_steps: u32,
    _pad0: u32,
    // x = dt_s [s], y = c0_ms [m/s], z = rho0 [kg/m^3], w = t_start_s [s]
    params: vec4<f32>,
};

struct AcousticPanel {
    // xyz = panel centroid [m], w = panel area dS [m^2]
    pos_area: vec4<f32>,
    // xyz = outward unit normal n, w = reserved
    normal_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FwhUniforms;
@group(0) @binding(1) var<storage, read> panels: array<AcousticPanel>;
// Flat [step * num_panels + panel_idx] of vec2<f32>(p_s_pa, dp_dt_pa_s)
@group(0) @binding(2) var<storage, read> history: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> mics: array<vec4<f32>>;
// Output [mic_idx * num_steps + step_idx] acoustic pressure p'(x_m, t) [Pa]
@group(0) @binding(4) var<storage, read_write> mic_p_out: array<f32>;

const INV_4PI: f32 = 0.0795774715;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let out_idx = (wid.x + wid.y * nwg.x) * 64u + lid;
    let total_out = u.num_mics * u.num_steps;
    if out_idx >= total_out {
        return;
    }

    let mic_idx = out_idx / u.num_steps;
    let step_idx = out_idx % u.num_steps;
    let dt = max(u.params.x, 1.0e-9);
    let c0 = max(u.params.y, 1.0);
    let t_obs = f32(step_idx) * dt;
    let mic_pos = mics[mic_idx].xyz;

    var p_sum = 0.0;
    let max_step_f = f32(u.num_steps - 1u);

    for (var pi = 0u; pi < u.num_panels; pi = pi + 1u) {
        let pan = panels[pi];
        let r_vec = mic_pos - pan.pos_area.xyz;
        let r = max(length(r_vec), 1.0e-5);
        let r_hat = r_vec / r;
        // Loading dipole projection cos(theta) = n . r_hat (Curle / Farassat 1A stationary surface)
        let cos_th = dot(pan.normal_pad.xyz, r_hat);
        if abs(cos_th) < 1.0e-7 {
            continue;
        }
        // Retarded source time tau = t_obs - r / c0
        let tau = t_obs - r / c0;
        let tau_step = tau / dt;
        if tau_step < 0.0 || tau_step > max_step_f {
            continue;
        }
        let s0 = min(u32(floor(tau_step)), u.num_steps - 1u);
        let s1 = min(s0 + 1u, u.num_steps - 1u);
        let frac = tau_step - f32(s0);

        let h0 = history[s0 * u.num_panels + pi];
        let h1 = history[s1 * u.num_panels + pi];
        let p_s = mix(h0.x, h1.x, frac);
        let dp_dt = mix(h0.y, h1.y, frac);

        // Exact Curle / Farassat 1A stationary dipole loading term:
        //   p'(x, t) = (1 / 4*pi) * sum [ cos(theta) * (dp_s/dtau / (c0*r) + p_s / r^2) * dS ]
        let area = pan.pos_area.w;
        p_sum += INV_4PI * area * cos_th * (dp_dt / (c0 * r) + p_s / (r * r));
    }

    mic_p_out[out_idx] = p_sum;
}
