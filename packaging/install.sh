#!/usr/bin/env bash
set -euo pipefail

# Rootless installer for GaleCFD on Linux and macOS.
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/Gak88/GaleCFD/main/packaging/install.sh | bash
#   OR local tarball verification: ./packaging/install.sh /path/to/galecfd-<ver>-<arch>-linux.tar.gz

LOCAL_ARCHIVE="${1:-}"
REPO="${GALECFD_REPO:-Gak88/GaleCFD}"
VERSION="${GALECFD_VERSION:-latest}"

OS_RAW="$(uname -s)"
ARCH_RAW="$(uname -m)"

case "${OS_RAW}" in
  Linux) OS_TAG="linux" ;;
  Darwin) OS_TAG="macos" ;;
  *)
    echo "Unsupported OS for install.sh: ${OS_RAW}. See docs/INSTALL.md for Windows packages." >&2
    exit 1
    ;;
esac

case "${ARCH_RAW}" in
  x86_64|amd64) ARCH_TAG="x86_64" ;;
  aarch64|arm64) ARCH_TAG="aarch64" ;;
  *)
    echo "Unsupported CPU architecture: ${ARCH_RAW}" >&2
    exit 1
    ;;
esac

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

if [[ -n "${LOCAL_ARCHIVE}" ]]; then
  ARCHIVE="${LOCAL_ARCHIVE}"
  if [[ ! -f "${ARCHIVE}" ]]; then
    echo "Error: local archive not found: ${ARCHIVE}" >&2
    exit 1
  fi
else
  if ! command -v curl >/dev/null 2>&1; then
    echo "Error: curl is required to download GaleCFD releases." >&2
    exit 1
  fi
  if [[ "${VERSION}" == "latest" ]]; then
    RESOLVED_URL="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest")"
    VERSION="${RESOLVED_URL##*/}"
    VERSION="${VERSION#v}"
    if [[ -z "${VERSION}" || "${VERSION}" == "latest" ]]; then
      VERSION="1.0.2"
    fi
  fi
  CLEAN_VER="${VERSION#v}"
  BASE_URL="https://github.com/${REPO}/releases/download/v${CLEAN_VER}"
  ARCHIVE_NAME="galecfd-${CLEAN_VER}-${ARCH_TAG}-${OS_TAG}.tar.gz"
  ARCHIVE="${TMP_DIR}/${ARCHIVE_NAME}"
  echo "Downloading ${BASE_URL}/${ARCHIVE_NAME} ..."
  curl -fSL "${BASE_URL}/${ARCHIVE_NAME}" -o "${ARCHIVE}"
fi

STAGE="${TMP_DIR}/unpacked"
mkdir -p "${STAGE}"
tar -xzf "${ARCHIVE}" -C "${STAGE}"

BIN_SRC=""
if [[ -x "${STAGE}/galecfd" ]]; then
  BIN_SRC="${STAGE}/galecfd"
elif [[ -x "${STAGE}/usr/bin/galecfd" ]]; then
  BIN_SRC="${STAGE}/usr/bin/galecfd"
else
  BIN_SRC="$(find "${STAGE}" -maxdepth 3 -type f -name galecfd -perm -111 | head -n1 || true)"
fi

if [[ -z "${BIN_SRC}" ]]; then
  echo "Error: galecfd binary not found inside ${ARCHIVE}" >&2
  exit 1
fi

BIN_DIR="${HOME}/.local/bin"
mkdir -p "${BIN_DIR}"
install -m 755 "${BIN_SRC}" "${BIN_DIR}/galecfd"

if [[ "${OS_TAG}" == "linux" ]]; then
  SHARE_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}"
  mkdir -p \
    "${SHARE_DIR}/applications" \
    "${SHARE_DIR}/metainfo" \
    "${SHARE_DIR}/icons/hicolor/scalable/apps" \
    "${SHARE_DIR}/icons/hicolor/256x256/apps" \
    "${SHARE_DIR}/icons/hicolor/512x512/apps"

  if [[ -f "${STAGE}/galecfd.desktop" ]]; then
    install -m 644 "${STAGE}/galecfd.desktop" "${SHARE_DIR}/applications/galecfd.desktop"
  fi
  if [[ -f "${STAGE}/org.galecfd.GaleCFD.metainfo.xml" ]]; then
    install -m 644 "${STAGE}/org.galecfd.GaleCFD.metainfo.xml" "${SHARE_DIR}/metainfo/org.galecfd.GaleCFD.metainfo.xml"
  fi
  if [[ -f "${STAGE}/galecfd.svg" ]]; then
    install -m 644 "${STAGE}/galecfd.svg" "${SHARE_DIR}/icons/hicolor/scalable/apps/galecfd.svg"
  fi
  if [[ -f "${STAGE}/galecfd-256.png" ]]; then
    install -m 644 "${STAGE}/galecfd-256.png" "${SHARE_DIR}/icons/hicolor/256x256/apps/galecfd.png"
  fi
  if [[ -f "${STAGE}/galecfd-512.png" ]]; then
    install -m 644 "${STAGE}/galecfd-512.png" "${SHARE_DIR}/icons/hicolor/512x512/apps/galecfd.png"
  fi
  if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "${SHARE_DIR}/applications" >/dev/null 2>&1 || true
  fi
fi

echo "Installed galecfd to ${BIN_DIR}/galecfd"
if [[ ":${PATH}:" != *":${BIN_DIR}:"* ]]; then
  echo "Add ${BIN_DIR} to your PATH (e.g. export PATH=\"\$HOME/.local/bin:\$PATH\")"
fi
