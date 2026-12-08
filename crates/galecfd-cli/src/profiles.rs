//! Runtime module profiles (`--profile`, `--modules`, `--strict-modules`) and shared pure-CPU helpers.

use clap::ValueEnum;
use galecfd_geo::{map_mesh_to_nested_level, voxelize_transformed_mesh, VoxelGrid};
use galecfd_lbm::{compute_auto_nested_bounds, GroundMode, NestedLevelSpec};
use std::collections::BTreeSet;

/// Supported BCP-47 locale codes recognized by the GUI & CLI `--lang` validator
/// (kept pure-CPU here so `galecfd-cli` never pulls in `egui` or fonts).
pub const SUPPORTED_LOCALE_CODES: &[&str] = &[
    "en", "zh-CN", "zh-TW", "es", "ru", "fr", "de", "pt", "ja", "ko", "it", "tr", "pl", "nl", "id",
    "vi", "uk", "cs", "sv", "ro", "el", "hu", "fi", "nb", "da",
];

/// Returns `true` if `raw` matches one of the 25 supported GaleCFD locales (handles BCP-47/POSIX variants).
#[must_use]
pub fn is_supported_locale(raw: &str) -> bool {
    let norm = raw.trim().replace('_', "-").to_ascii_lowercase();
    if norm.is_empty() {
        return false;
    }
    let norm = norm.split('.').next().unwrap_or(&norm);
    if matches!(
        norm,
        "en" | "es"
            | "ru"
            | "fr"
            | "de"
            | "pt"
            | "ja"
            | "ko"
            | "it"
            | "tr"
            | "pl"
            | "nl"
            | "id"
            | "in"
            | "vi"
            | "uk"
            | "cs"
            | "sv"
            | "ro"
            | "el"
            | "hu"
            | "fi"
            | "nb"
            | "no"
            | "da"
            | "zh"
            | "zh-cn"
            | "zh-sg"
            | "zh-hans"
            | "zh-tw"
            | "zh-hk"
            | "zh-mo"
            | "zh-hant"
    ) {
        return true;
    }
    let primary = norm.split('-').next().unwrap_or(norm);
    matches!(
        primary,
        "en" | "zh"
            | "es"
            | "ru"
            | "fr"
            | "de"
            | "pt"
            | "ja"
            | "ko"
            | "it"
            | "tr"
            | "pl"
            | "nl"
            | "id"
            | "vi"
            | "uk"
            | "cs"
            | "sv"
            | "ro"
            | "el"
            | "hu"
            | "fi"
            | "nb"
            | "no"
            | "da"
    )
}

/// High-level task profile controlling which optional Layer-2 physics modules start active.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum RuntimeProfile {
    /// All compiled modules active (`internal`, `transport`, plus future modules when compiled).
    Full,
    /// Minimal external-aerodynamics core only (zero optional module buffers allocated).
    Lite,
    /// External wind-tunnel aerodynamics (`transport` probes optional; `internal` off by default).
    Aero,
    /// Internal cooling / fans / porous media + scalar/probes (`internal`, `transport`).
    Cooling,
    /// 2D D2Q9 lab only (zero 3D optional module buffers).
    #[value(name = "2d")]
    Lab2d,
}

impl Default for RuntimeProfile {
    fn default() -> Self {
        if compiled_module_ids().is_empty() {
            Self::Lite
        } else {
            Self::Full
        }
    }
}

/// Returns the list of Layer-2 physics module IDs compiled into this build via Cargo features.
#[must_use]
#[allow(clippy::vec_init_then_push, unused_mut)]
pub fn compiled_module_ids() -> Vec<&'static str> {
    let mut mods = Vec::new();
    #[cfg(feature = "internal")]
    mods.push("internal");
    #[cfg(feature = "transport")]
    mods.push("transport");
    #[cfg(feature = "thermal")]
    mods.push("thermal");
    #[cfg(feature = "analytics")]
    mods.push("analytics");
    #[cfg(feature = "multiphase")]
    mods.push("multiphase");
    #[cfg(feature = "rotors")]
    mods.push("rotors");
    #[cfg(feature = "rarefied")]
    mods.push("rarefied");
    #[cfg(feature = "fsi")]
    mods.push("fsi");
    #[cfg(feature = "opt")]
    mods.push("opt");
    mods
}

/// Resolves the set of active module IDs for a given `--profile` and optional `--modules <csv>` override.
/// Returns `Err` if `--modules` explicitly requests a module that is not compiled into this binary.
pub fn resolve_active_modules(
    profile: RuntimeProfile,
    modules_csv: Option<&str>,
) -> anyhow::Result<Vec<String>> {
    let compiled: BTreeSet<&'static str> = compiled_module_ids().into_iter().collect();

    if let Some(csv) = modules_csv {
        let trimmed = csv.trim();
        if trimmed.eq_ignore_ascii_case("none") || trimmed.is_empty() {
            return Ok(Vec::new());
        }
        let mut active = BTreeSet::new();
        for raw in trimmed.split(',') {
            let id = raw.trim().to_ascii_lowercase();
            if id.is_empty() || id == "none" {
                continue;
            }
            if id == "all" {
                for &m in &compiled {
                    active.insert(m.to_string());
                }
                continue;
            }
            if !compiled.contains(id.as_str()) {
                let avail = if compiled.is_empty() {
                    "(none — built in Lite profile)".to_string()
                } else {
                    compiled.iter().copied().collect::<Vec<_>>().join(", ")
                };
                anyhow::bail!(
                    "Requested module `{id}` is not compiled into this binary. Compiled modules: {avail}"
                );
            }
            active.insert(id);
        }
        return Ok(active.into_iter().collect());
    }

    let desired: &[&str] = match profile {
        RuntimeProfile::Full | RuntimeProfile::Cooling => &["internal", "transport", "thermal"],
        RuntimeProfile::Aero => &["transport"],
        RuntimeProfile::Lite | RuntimeProfile::Lab2d => &[],
    };
    Ok(desired
        .iter()
        .copied()
        .filter(|id| compiled.contains(id))
        .map(str::to_string)
        .collect())
}

/// Builds a 2:1 refined nested patch around `coarse_voxel`'s obstacle mesh.
#[must_use]
pub fn build_auto_nested_patch(
    coarse_voxel: &VoxelGrid,
    ground_mode: GroundMode,
    z_periodic: bool,
    max_fine_cells: usize,
) -> (NestedLevelSpec, VoxelGrid) {
    let (origin, dims) = compute_auto_nested_bounds(
        [coarse_voxel.nx, coarse_voxel.ny, coarse_voxel.nz],
        coarse_voxel.transformed_mesh.bounds_min,
        coarse_voxel.transformed_mesh.bounds_max,
        ground_mode,
        z_periodic,
        max_fine_cells,
    );
    let fine_mesh = map_mesh_to_nested_level(&coarse_voxel.transformed_mesh, origin);
    let fine_voxel = voxelize_transformed_mesh(fine_mesh, dims[0], dims[1], dims[2]);
    let spec = NestedLevelSpec {
        origin_in_parent: origin,
        dims,
        sdf: fine_voxel.sdf.clone(),
    };
    (spec, fine_voxel)
}
