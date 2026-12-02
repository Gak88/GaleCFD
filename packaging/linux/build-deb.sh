#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN_PATH="${1:-${ROOT_DIR}/target/release/galecfd}"
OUT_DIR="${2:-${ROOT_DIR}/dist-packages}"
VERSION="${VERSION:-$(sed -n 's/^version = "\([^"]*\)"/\1/p' "${ROOT_DIR}/Cargo.toml" | head -n1)}"
DEB_VERSION="${VERSION//-/\~}"

if [[ ! -x "${BIN_PATH}" ]]; then
  echo "Error: executable binary not found at ${BIN_PATH}" >&2
  exit 1
fi

if command -v dpkg >/dev/null 2>&1; then
  DEB_ARCH="$(dpkg --print-architecture)"
else
  case "$(uname -m)" in
    x86_64|amd64) DEB_ARCH="amd64" ;;
    aarch64|arm64) DEB_ARCH="arm64" ;;
    *) DEB_ARCH="$(uname -m)" ;;
  esac
fi

mkdir -p "${OUT_DIR}"
STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "${STAGE_DIR}"' EXIT

mkdir -p \
  "${STAGE_DIR}/DEBIAN" \
  "${STAGE_DIR}/usr/bin" \
  "${STAGE_DIR}/usr/share/applications" \
  "${STAGE_DIR}/usr/share/metainfo" \
  "${STAGE_DIR}/usr/share/icons/hicolor/scalable/apps" \
  "${STAGE_DIR}/usr/share/icons/hicolor/256x256/apps" \
  "${STAGE_DIR}/usr/share/icons/hicolor/512x512/apps" \
  "${STAGE_DIR}/usr/share/doc/galecfd"

install -m 755 "${BIN_PATH}" "${STAGE_DIR}/usr/bin/galecfd"
install -m 644 "${ROOT_DIR}/packaging/linux/galecfd.desktop" "${STAGE_DIR}/usr/share/applications/galecfd.desktop"
install -m 644 "${ROOT_DIR}/packaging/linux/org.galecfd.GaleCFD.metainfo.xml" "${STAGE_DIR}/usr/share/metainfo/org.galecfd.GaleCFD.metainfo.xml"
install -m 644 "${ROOT_DIR}/assets/icon.svg" "${STAGE_DIR}/usr/share/icons/hicolor/scalable/apps/galecfd.svg"
install -m 644 "${ROOT_DIR}/assets/icon-256.png" "${STAGE_DIR}/usr/share/icons/hicolor/256x256/apps/galecfd.png"
install -m 644 "${ROOT_DIR}/assets/icon.png" "${STAGE_DIR}/usr/share/icons/hicolor/512x512/apps/galecfd.png"
install -m 644 "${ROOT_DIR}/LICENSE-MIT" "${STAGE_DIR}/usr/share/doc/galecfd/LICENSE-MIT"
install -m 644 "${ROOT_DIR}/LICENSE-APACHE" "${STAGE_DIR}/usr/share/doc/galecfd/LICENSE-APACHE"

INSTALLED_SIZE="$(du -sk "${STAGE_DIR}/usr" | cut -f1)"

cat > "${STAGE_DIR}/DEBIAN/control" <<EOF
Package: galecfd
Version: ${DEB_VERSION}
Section: science
Priority: optional
Architecture: ${DEB_ARCH}
Installed-Size: ${INSTALLED_SIZE}
Maintainer: Gak88 <87578068+Gak88@users.noreply.github.com>
Homepage: https://github.com/Gak88/GaleCFD
Depends: libc6, libvulkan1, libxkbcommon0
Description: Real-time 3D GPU Lattice Boltzmann Virtual Wind Tunnel & Fan CFD
 GaleCFD is a pure-Rust + wgpu D3Q19 HRR-Cumulant LBM virtual wind tunnel and
 cooling-fan simulator running on Vulkan, Metal, DirectX 12, and WebGPU.
EOF

OUT_DEB="${OUT_DIR}/galecfd_${VERSION}_${DEB_ARCH}.deb"
dpkg-deb --build --root-owner-group "${STAGE_DIR}" "${OUT_DEB}"
echo "Built Debian package: ${OUT_DEB}"
