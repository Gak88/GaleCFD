struct PartialReduce {
    fx: f32,
    fy: f32,
    fz: f32,
    mass: f32,
    fluid_count: u32,
    bad_count: u32,
    fan_rho_sum: f32,
    fan_u_sum: f32,
    fan_cell_count: u32,
    amb_rho_sum: f32,
    amb_cell_count: u32,
    peak_u_lb: f32,
    jet_u_sum: f32,
    jet_cell_count: u32,
    _pad0: u32,
    fan_p_cell_count: u32,
    mx: f32,
    my: f32,
    mz: f32,
    _pad_m: f32,
};

struct TotalReduce {
    fx: f32,
    fy: f32,
    fz: f32,
    mass: f32,
    fluid_count: u32,
    bad_count: u32,
    fan_rho_sum: f32,
    fan_u_sum: f32,
    fan_cell_count: u32,
    amb_rho_sum: f32,
    amb_cell_count: u32,
    peak_u_lb: f32,
    jet_u_sum: f32,
    jet_cell_count: u32,
    num_partials: u32,
    fan_p_cell_count: u32,
    mx: f32,
    my: f32,
    mz: f32,
    _pad_m: f32,
};

@group(0) @binding(0) var<storage, read> partials: array<PartialReduce>;
@group(0) @binding(1) var<storage, read_write> total: TotalReduce;

var<workgroup> wg_fx: array<f32, 128>;
var<workgroup> wg_fy: array<f32, 128>;
var<workgroup> wg_fz: array<f32, 128>;
var<workgroup> wg_mx: array<f32, 128>;
var<workgroup> wg_my: array<f32, 128>;
var<workgroup> wg_mz: array<f32, 128>;
var<workgroup> wg_mass: array<f32, 128>;
var<workgroup> wg_fluid: array<u32, 128>;
var<workgroup> wg_bad: array<u32, 128>;
var<workgroup> wg_fan_rho: array<f32, 128>;
var<workgroup> wg_fan_u: array<f32, 128>;
var<workgroup> wg_fan_cnt: array<u32, 128>;
var<workgroup> wg_amb_rho: array<f32, 128>;
var<workgroup> wg_amb_cnt: array<u32, 128>;
var<workgroup> wg_peak_u: array<f32, 128>;
var<workgroup> wg_jet_u: array<f32, 128>;
var<workgroup> wg_jet_cnt: array<u32, 128>;
var<workgroup> wg_fan_p_cnt: array<u32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let count = total.num_partials;
    var s_fx = 0.0;
    var s_fy = 0.0;
    var s_fz = 0.0;
    var s_mx = 0.0;
    var s_my = 0.0;
    var s_mz = 0.0;
    var s_mass = 0.0;
    var s_fluid = 0u;
    var s_bad = 0u;
    var s_fan_rho = 0.0;
    var s_fan_u = 0.0;
    var s_fan_cnt = 0u;
    var s_amb_rho = 0.0;
    var s_amb_cnt = 0u;
    var s_peak_u = 0.0;
    var s_jet_u = 0.0;
    var s_jet_cnt = 0u;
    var s_fan_p_cnt = 0u;

    for (var i = lid; i < count; i = i + 128u) {
        let p = partials[i];
        s_fx = s_fx + p.fx;
        s_fy = s_fy + p.fy;
        s_fz = s_fz + p.fz;
        s_mx = s_mx + p.mx;
        s_my = s_my + p.my;
        s_mz = s_mz + p.mz;
        s_mass = s_mass + p.mass;
        s_fluid = s_fluid + p.fluid_count;
        s_bad = s_bad + p.bad_count;
        s_fan_rho = s_fan_rho + p.fan_rho_sum;
        s_fan_u = s_fan_u + p.fan_u_sum;
        s_fan_cnt = s_fan_cnt + p.fan_cell_count;
        s_amb_rho = s_amb_rho + p.amb_rho_sum;
        s_amb_cnt = s_amb_cnt + p.amb_cell_count;
        s_peak_u = max(s_peak_u, p.peak_u_lb);
        s_jet_u = s_jet_u + p.jet_u_sum;
        s_jet_cnt = s_jet_cnt + p.jet_cell_count;
        s_fan_p_cnt = s_fan_p_cnt + p.fan_p_cell_count;
    }

    wg_fx[lid] = s_fx;
    wg_fy[lid] = s_fy;
    wg_fz[lid] = s_fz;
    wg_mx[lid] = s_mx;
    wg_my[lid] = s_my;
    wg_mz[lid] = s_mz;
    wg_mass[lid] = s_mass;
    wg_fluid[lid] = s_fluid;
    wg_bad[lid] = s_bad;
    wg_fan_rho[lid] = s_fan_rho;
    wg_fan_u[lid] = s_fan_u;
    wg_fan_cnt[lid] = s_fan_cnt;
    wg_amb_rho[lid] = s_amb_rho;
    wg_amb_cnt[lid] = s_amb_cnt;
    wg_peak_u[lid] = s_peak_u;
    wg_jet_u[lid] = s_jet_u;
    wg_jet_cnt[lid] = s_jet_cnt;
    wg_fan_p_cnt[lid] = s_fan_p_cnt;
    workgroupBarrier();

    for (var stride = 64u; stride > 0u; stride = stride >> 1u) {
        if lid < stride {
            wg_fx[lid] = wg_fx[lid] + wg_fx[lid + stride];
            wg_fy[lid] = wg_fy[lid] + wg_fy[lid + stride];
            wg_fz[lid] = wg_fz[lid] + wg_fz[lid + stride];
            wg_mx[lid] = wg_mx[lid] + wg_mx[lid + stride];
            wg_my[lid] = wg_my[lid] + wg_my[lid + stride];
            wg_mz[lid] = wg_mz[lid] + wg_mz[lid + stride];
            wg_mass[lid] = wg_mass[lid] + wg_mass[lid + stride];
            wg_fluid[lid] = wg_fluid[lid] + wg_fluid[lid + stride];
            wg_bad[lid] = wg_bad[lid] + wg_bad[lid + stride];
            wg_fan_rho[lid] = wg_fan_rho[lid] + wg_fan_rho[lid + stride];
            wg_fan_u[lid] = wg_fan_u[lid] + wg_fan_u[lid + stride];
            wg_fan_cnt[lid] = wg_fan_cnt[lid] + wg_fan_cnt[lid + stride];
            wg_amb_rho[lid] = wg_amb_rho[lid] + wg_amb_rho[lid + stride];
            wg_amb_cnt[lid] = wg_amb_cnt[lid] + wg_amb_cnt[lid + stride];
            wg_peak_u[lid] = max(wg_peak_u[lid], wg_peak_u[lid + stride]);
            wg_jet_u[lid] = wg_jet_u[lid] + wg_jet_u[lid + stride];
            wg_jet_cnt[lid] = wg_jet_cnt[lid] + wg_jet_cnt[lid + stride];
            wg_fan_p_cnt[lid] = wg_fan_p_cnt[lid] + wg_fan_p_cnt[lid + stride];
        }
        workgroupBarrier();
    }

    if lid == 0u {
        total.fx = wg_fx[0];
        total.fy = wg_fy[0];
        total.fz = wg_fz[0];
        total.mx = wg_mx[0];
        total.my = wg_my[0];
        total.mz = wg_mz[0];
        total.mass = wg_mass[0];
        total.fluid_count = wg_fluid[0];
        total.bad_count = wg_bad[0];
        total.fan_rho_sum = wg_fan_rho[0];
        total.fan_u_sum = wg_fan_u[0];
        total.fan_cell_count = wg_fan_cnt[0];
        total.amb_rho_sum = wg_amb_rho[0];
        total.amb_cell_count = wg_amb_cnt[0];
        total.peak_u_lb = wg_peak_u[0];
        total.jet_u_sum = wg_jet_u[0];
        total.jet_cell_count = wg_jet_cnt[0];
        total.fan_p_cell_count = wg_fan_p_cnt[0];
    }
}
