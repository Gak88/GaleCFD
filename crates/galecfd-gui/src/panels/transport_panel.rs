//! Feature-gated UI bridge for `galecfd-transport` (`#[cfg(feature = "transport")]`).

use galecfd_gpu::{OverlayPrimitive, PhysicsModule};
use galecfd_project::{FluxPlaneSpec, LineRakeSpec, PassiveScalarConfig, PointProbeSpec};
use galecfd_transport::TransportModule;

/// Collects declarative 3D overlays (point probe crosshair, line rake, flux-plane quads) from
/// [`TransportModule`] so `galecfd-render` draws them with zero coupling.
#[must_use]
pub fn collect_transport_overlays(
    scalar: PassiveScalarConfig,
    point_probe: Option<PointProbeSpec>,
    line_rake: Option<LineRakeSpec>,
    flux_planes: &[FluxPlaneSpec],
) -> Vec<OverlayPrimitive> {
    let mut module = TransportModule::default();
    module.scalar_config = scalar;
    module.point_probe = point_probe;
    module.line_rake = line_rake;
    module.flux_planes = flux_planes.to_vec();
    module.overlays()
}
