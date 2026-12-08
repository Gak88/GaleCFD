//! Feature-gated UI bridge for `galecfd-internal` (`#[cfg(feature = "internal")]`).

use galecfd_fans::FanPort;
use galecfd_gpu::{OverlayPrimitive, PhysicsModule};
use galecfd_internal::InternalFlowModule;
use galecfd_project::{DuctBoundaryConfig, PorousZone};

/// Collects declarative 3D overlays (fan intake/exhaust disks + porous wireframes) from
/// [`InternalFlowModule`] so `galecfd-render` draws them with zero coupling.
#[must_use]
pub fn collect_internal_overlays(
    ports: &[FanPort],
    porous_zones: &[PorousZone],
    duct_bc: &DuctBoundaryConfig,
) -> Vec<OverlayPrimitive> {
    let module = InternalFlowModule::new(ports.to_vec(), porous_zones.to_vec(), duct_bc.clone());
    module.overlays()
}
