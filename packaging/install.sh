#!/usr/bin/env bash
set -euo pipefail

# Rootless modular component installer for GaleCFD on Linux and macOS.
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/Gak88/GaleCFD/main/packaging/install.sh | bash
#   ./packaging/install.sh [--profile full|lite] [--with-cli] [--with-plugins] [--with-assets] [local-archive.tar.gz]

LOCAL_ARCHIVE=""
PROFILE="${GALECFD_PROFILE:-full}"
WITH_CLI=0
WITH_PLUGINS=0
WITH_ASSETS=0
REPO="${GALECFD_REPO:-Gak88/GaleCFD}"
VERSION="${GALECFD_VERSION:-latest}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      PROFILE="${2:-full}"
      shift 2
      ;;
    --with-cli)
      WITH_CLI=1
      shift
      ;;
    --with-plugins)
      WITH_PLUGINS=1
      shift
      ;;
    --with-assets)
      WITH_ASSETS=1
      shift
      ;;
    -h|--help)
      echo "Usage: install.sh [--profile full|lite] [--with-cli] [--with-plugins] [--with-assets] [archive.tar.gz]"
      exit 0
      ;;
    *)
      LOCAL_ARCHIVE="$1"
      shift
      ;;
  esac
done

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
  BASE_URL=""
  CLEAN_VER="${VERSION#v}"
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
      VERSION="1.2.1"
    fi
  fi
  CLEAN_VER="${VERSION#v}"
  BASE_URL="https://github.com/${REPO}/releases/download/v${CLEAN_VER}"
  ARCHIVE_NAME="galecfd-${CLEAN_VER}-${ARCH_TAG}-${OS_TAG}.tar.gz"
  ARCHIVE="${TMP_DIR}/${ARCHIVE_NAME}"
  echo "Downloading ${BASE_URL}/${ARCHIVE_NAME} (profile=${PROFILE}) ..."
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

if [[ "${WITH_CLI}" -eq 1 ]]; then
  CLI_SRC="$(find "${STAGE}" -maxdepth 3 -type f -name galecfd-cli -perm -111 | head -n1 || true)"
  if [[ -n "${CLI_SRC}" ]]; then
    install -m 755 "${CLI_SRC}" "${BIN_DIR}/galecfd-cli"
    echo "Installed galecfd-cli to ${BIN_DIR}/galecfd-cli"
  elif [[ -n "${BASE_URL}" ]]; then
    CLI_ARCH="${TMP_DIR}/galecfd-cli.tar.gz"
    if curl -fsSL "${BASE_URL}/galecfd-cli-${CLEAN_VER}-${ARCH_TAG}-${OS_TAG}.tar.gz" -o "${CLI_ARCH}"; then
      mkdir -p "${TMP_DIR}/cli"
      tar -xzf "${CLI_ARCH}" -C "${TMP_DIR}/cli"
      if [[ -x "${TMP_DIR}/cli/galecfd-cli" ]]; then
        install -m 755 "${TMP_DIR}/cli/galecfd-cli" "${BIN_DIR}/galecfd-cli"
        echo "Installed galecfd-cli to ${BIN_DIR}/galecfd-cli"
      fi
    fi
  fi
fi

if [[ "${WITH_PLUGINS}" -eq 1 && -n "${BASE_URL}" ]]; then
  PLUGIN_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/galecfd/plugins"
  mkdir -p "${PLUGIN_DIR}"
  for pkg in galecfd-freecad-plugin.zip galecfd-blender-addon.zip galecfd-cadcraft-addon.zip; do
    curl -fsSL "${BASE_URL}/${pkg}" -o "${PLUGIN_DIR}/${pkg}" || true
  done
  echo "Downloaded CAD plugin archives into ${PLUGIN_DIR}"
fi

if [[ "${WITH_ASSETS}" -eq 1 ]]; then
  ASSETS_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/galecfd/assets"
  mkdir -p "${ASSETS_DIR}"
  (cd "${ASSETS_DIR}" && "${BIN_DIR}/galecfd" --export-assets >/dev/null 2>&1 || true)
  echo "Exported sample geometry assets into ${ASSETS_DIR}"
fi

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

echo "Installed galecfd (profile=${PROFILE}) to ${BIN_DIR}/galecfd"
if [[ ":${PATH}:" != *":${BIN_DIR}:"* ]]; then
  echo "Add ${BIN_DIR} to your PATH (e.g. export PATH=\"\$HOME/.local/bin:\$PATH\")"
fi
