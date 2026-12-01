#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN_PATH="${1:-${ROOT_DIR}/target/release/galecfd}"
OUT_DIR="${2:-${ROOT_DIR}/dist-packages}"
VERSION="${VERSION:-$(sed -n 's/^version = "\([^"]*\)"/\1/p' "${ROOT_DIR}/Cargo.toml" | head -n1)}"
ARCH="${ARCH:-$(uname -m)}"
case "${ARCH}" in
  x86_64) ARCH_LABEL="x86_64" ;;
  arm64|aarch64) ARCH_LABEL="arm64" ;;
  *) ARCH_LABEL="${ARCH}" ;;
esac

if [[ ! -x "${BIN_PATH}" ]]; then
  echo "Error: executable binary not found at ${BIN_PATH}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

APP_DIR="${WORK_DIR}/GaleCFD.app"
mkdir -p "${APP_DIR}/Contents/MacOS" "${APP_DIR}/Contents/Resources"
install -m 755 "${BIN_PATH}" "${APP_DIR}/Contents/MacOS/galecfd"
install -m 644 "${ROOT_DIR}/assets/icon.png" "${APP_DIR}/Contents/Resources/icon.png"
install -m 644 "${ROOT_DIR}/assets/icon.svg" "${APP_DIR}/Contents/Resources/icon.svg"

if command -v iconutil >/dev/null 2>&1 && command -v sips >/dev/null 2>&1; then
  ICONSET="${WORK_DIR}/GaleCFD.iconset"
  mkdir -p "${ICONSET}"
  for sz in 16 32 64 128 256 512; do
    sips -z "${sz}" "${sz}" "${ROOT_DIR}/assets/icon.png" --out "${ICONSET}/icon_${sz}x${sz}.png" >/dev/null
  done
  iconutil -c icns "${ICONSET}" -o "${APP_DIR}/Contents/Resources/GaleCFD.icns" || true
fi

cat > "${APP_DIR}/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>GaleCFD</string>
  <key>CFBundleDisplayName</key><string>GaleCFD</string>
  <key>CFBundleIdentifier</key><string>org.galecfd.GaleCFD</string>
  <key>CFBundleVersion</key><string>${VERSION}</string>
  <key>CFBundleShortVersionString</key><string>${VERSION}</string>
  <key>CFBundleExecutable</key><string>galecfd</string>
  <key>CFBundleIconFile</key><string>GaleCFD</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
</dict>
</plist>
EOF

if command -v hdiutil >/dev/null 2>&1; then
  DMG_STAGE="${WORK_DIR}/dmg-root"
  mkdir -p "${DMG_STAGE}"
  cp -R "${APP_DIR}" "${DMG_STAGE}/"
  ln -s /Applications "${DMG_STAGE}/Applications"
  OUT_DMG="${OUT_DIR}/GaleCFD-${VERSION}-${ARCH_LABEL}.dmg"
  DMG_OK=0
  for attempt in 1 2 3; do
    if hdiutil create -volname "GaleCFD ${VERSION}" -srcfolder "${DMG_STAGE}" -ov -format UDZO "${OUT_DMG}"; then
      DMG_OK=1
      break
    fi
    echo "hdiutil attempt ${attempt} failed, retrying..." >&2
    sleep 2
  done
  if [[ "${DMG_OK}" -ne 1 ]]; then
    echo "Error: hdiutil create failed after 3 attempts" >&2
    exit 1
  fi
  echo "Built macOS DMG: ${OUT_DMG}"
else
  OUT_TAR="${OUT_DIR}/GaleCFD-${VERSION}-${ARCH_LABEL}-macos-app.tar.gz"
  tar -C "${WORK_DIR}" -czf "${OUT_TAR}" "GaleCFD.app"
  echo "hdiutil unavailable (non-macOS host); built app bundle tarball: ${OUT_TAR}"
fi
