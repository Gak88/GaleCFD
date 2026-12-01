#!/usr/bin/env bash
set -euo pipefail

TAR_ONLY=0
if [[ "${1:-}" == "--tar-only" ]]; then
  TAR_ONLY=1
  shift
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN_PATH="${1:-${ROOT_DIR}/target/release/galecfd}"
OUT_DIR="${2:-${ROOT_DIR}/dist-packages}"
VERSION="${VERSION:-$(sed -n 's/^version = "\([^"]*\)"/\1/p' "${ROOT_DIR}/Cargo.toml" | head -n1)}"
ARCH="${ARCH:-$(uname -m)}"

if [[ ! -x "${BIN_PATH}" ]]; then
  echo "Error: executable binary not found at ${BIN_PATH}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

# 1. Portable tar.gz archive (used by install.sh and direct tarball downloads)
TAR_STAGE="${WORK_DIR}/galecfd-${VERSION}-${ARCH}-linux"
mkdir -p "${TAR_STAGE}"
install -m 755 "${BIN_PATH}" "${TAR_STAGE}/galecfd"
install -m 644 "${ROOT_DIR}/packaging/linux/galecfd.desktop" "${TAR_STAGE}/galecfd.desktop"
install -m 644 "${ROOT_DIR}/packaging/linux/org.galecfd.GaleCFD.metainfo.xml" "${TAR_STAGE}/org.galecfd.GaleCFD.metainfo.xml"
install -m 644 "${ROOT_DIR}/assets/icon.svg" "${TAR_STAGE}/galecfd.svg"
install -m 644 "${ROOT_DIR}/assets/icon-256.png" "${TAR_STAGE}/galecfd-256.png"
install -m 644 "${ROOT_DIR}/assets/icon.png" "${TAR_STAGE}/galecfd-512.png"
install -m 644 "${ROOT_DIR}/LICENSE-MIT" "${TAR_STAGE}/LICENSE-MIT"
install -m 644 "${ROOT_DIR}/LICENSE-APACHE" "${TAR_STAGE}/LICENSE-APACHE"

OUT_TAR="${OUT_DIR}/galecfd-${VERSION}-${ARCH}-linux.tar.gz"
tar -C "${TAR_STAGE}" -czf "${OUT_TAR}" .
echo "Built portable tarball: ${OUT_TAR}"

if [[ "${TAR_ONLY}" -eq 1 ]]; then
  exit 0
fi

# 2. AppImage AppDir assembly
APPDIR="${WORK_DIR}/AppDir"
mkdir -p \
  "${APPDIR}/usr/bin" \
  "${APPDIR}/usr/share/applications" \
  "${APPDIR}/usr/share/metainfo" \
  "${APPDIR}/usr/share/icons/hicolor/scalable/apps" \
  "${APPDIR}/usr/share/icons/hicolor/256x256/apps" \
  "${APPDIR}/usr/share/icons/hicolor/512x512/apps"

install -m 755 "${BIN_PATH}" "${APPDIR}/usr/bin/galecfd"
install -m 644 "${ROOT_DIR}/packaging/linux/galecfd.desktop" "${APPDIR}/galecfd.desktop"
install -m 644 "${ROOT_DIR}/packaging/linux/galecfd.desktop" "${APPDIR}/usr/share/applications/galecfd.desktop"
install -m 644 "${ROOT_DIR}/packaging/linux/org.galecfd.GaleCFD.metainfo.xml" "${APPDIR}/usr/share/metainfo/org.galecfd.GaleCFD.metainfo.xml"
install -m 644 "${ROOT_DIR}/assets/icon.svg" "${APPDIR}/galecfd.svg"
install -m 644 "${ROOT_DIR}/assets/icon.png" "${APPDIR}/galecfd.png"
install -m 644 "${ROOT_DIR}/assets/icon.png" "${APPDIR}/.DirIcon"
install -m 644 "${ROOT_DIR}/assets/icon.svg" "${APPDIR}/usr/share/icons/hicolor/scalable/apps/galecfd.svg"
install -m 644 "${ROOT_DIR}/assets/icon-256.png" "${APPDIR}/usr/share/icons/hicolor/256x256/apps/galecfd.png"
install -m 644 "${ROOT_DIR}/assets/icon.png" "${APPDIR}/usr/share/icons/hicolor/512x512/apps/galecfd.png"

cat > "${APPDIR}/AppRun" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${HERE}/usr/bin/galecfd" "$@"
EOF
chmod +x "${APPDIR}/AppRun"

APPIMAGETOOL="${APPIMAGETOOL:-$(command -v appimagetool || true)}"
if [[ -z "${APPIMAGETOOL}" ]]; then
  echo "Notice: appimagetool not installed; AppImage skipped (tarball ready at ${OUT_TAR})." >&2
  exit 0
fi

OUT_APPIMAGE="${OUT_DIR}/GaleCFD-${VERSION}-${ARCH}.AppImage"
ARCH="${ARCH}" "${APPIMAGETOOL}" --no-appstream "${APPDIR}" "${OUT_APPIMAGE}"
echo "Built AppImage: ${OUT_APPIMAGE}"
