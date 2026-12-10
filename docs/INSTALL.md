# Installing GaleCFD v1.2.1

GaleCFD runs on **Linux, Windows, macOS, and modern WebGPU browsers**, with native Vulkan, Metal, DirectX 12, and WebGPU GPU acceleration.

---

## 1. Browser (WebGPU)

Open the live WebGPU build directly at **[https://gak88.github.io/GaleCFD/](https://gak88.github.io/GaleCFD/)**:
- **Windows / macOS:** Chrome/Edge 113+ or Safari 17.4+ with hardware acceleration enabled.
- **Linux (Chrome / Chromium / Brave / Edge / YaBrowser):** Hardware WebGPU and Vulkan are often disabled by default on Linux. Enable `chrome://flags/#enable-unsafe-webgpu` and `chrome://flags/#enable-vulkan` (`edge://flags/`, `brave://flags/`, `browser://flags/` in YaBrowser; also verify `#ignore-gpu-blocklist` if `webgpu found no adapters` occurs), relaunch the browser, and reload the page.
- Load `.stl`, `.obj`, `.3mf`, `.dxf`, or `.svg` files via drag-and-drop onto the 3D viewport, or select built-in aerodynamic and cooling-fan benchmark geometries.

To serve the WebGPU build locally from source:
```bash
rustup target add wasm32-unknown-unknown
cargo install trunk
trunk serve --release
```

---

## 2. Ubuntu / Debian / Linux Mint / Pop!_OS (`.deb`)

Download `galecfd_1.2.1_amd64.deb` from the [Releases](https://github.com/Gak88/GaleCFD/releases) page, then install:
```bash
sudo apt install ./galecfd_1.2.1_amd64.deb
```
Launch from your application menu (**GaleCFD**) or terminal (`galecfd`).

---

## 3. Fedora / openSUSE / RHEL (`.rpm`)

Download `galecfd-1.2.1-1.x86_64.rpm` from [Releases](https://github.com/Gak88/GaleCFD/releases):
```bash
# Fedora / RHEL
sudo dnf install ./galecfd-1.2.1-1.x86_64.rpm

# openSUSE
sudo zypper install ./galecfd-1.2.1-1.x86_64.rpm
```

---

## 4. Arch Linux / Manjaro / EndeavourOS / SteamOS (AUR)

Using the included manifests in `packaging/arch/`:
```bash
# Binary package (fast)
mkdir -p /tmp/galecfd-bin-build && cp packaging/arch/PKGBUILD /tmp/galecfd-bin-build/ && cd /tmp/galecfd-bin-build && makepkg -si

# OR build directly from source
mkdir -p /tmp/galecfd-src-build && cp packaging/arch/PKGBUILD-src /tmp/galecfd-src-build/PKGBUILD && cd /tmp/galecfd-src-build && makepkg -si
```
Required runtime libraries: `vulkan-icd-loader`, `libxkbcommon`, `wayland`, `gtk3`.

---

## 5. Any Linux Distribution (AppImage, One-Line `install.sh`, Flatpak)

### Rootless One-Line Installer (`~/.local/bin`)
Installs `galecfd`, `.desktop` file associations (`.stl/.obj/.dxf/.svg`), and icons into `~/.local/` without `sudo`:
```bash
curl -fsSL https://raw.githubusercontent.com/Gak88/GaleCFD/main/packaging/install.sh | bash
```
Or install from a local release tarball:
```bash
./packaging/install.sh galecfd-1.2.1-x86_64-linux.tar.gz
```

### Universal Portable `.AppImage`
```bash
chmod +x GaleCFD-1.2.1-x86_64.AppImage
./GaleCFD-1.2.1-x86_64.AppImage
```

### Flatpak Manifest
Manifest ready at [`packaging/flatpak/org.galecfd.GaleCFD.yml`](../packaging/flatpak/org.galecfd.GaleCFD.yml):
```bash
flatpak-builder --user --install --force-clean build-dir packaging/flatpak/org.galecfd.GaleCFD.yml
flatpak run org.galecfd.GaleCFD
```

### Linux GPU / Vulkan / Wayland Troubleshooting
- **Missing Vulkan ICD:** install Mesa Vulkan (`mesa-vulkan-drivers` on Debian/Ubuntu, `mesa-vulkan-drivers` on Fedora, `vulkan-radeon` / `vulkan-intel` / `nvidia-utils` on Arch). Verify with `vulkaninfo --summary`.
- **Wayland vs X11 fallback:** if a compositing issue occurs on Wayland, force XWayland via `WAYLAND_DISPLAY="" galecfd` or force Wayland via `WINIT_UNIX_BACKEND=wayland`.
- **VRAM budgeting (Pure FP32 + Auto-Octree):** dense `Ultra` (`512×256×256` pure FP32) requires ~3.1–4.1 GiB VRAM (`>= 6 GiB` GPU recommended); enabling **Nested 2:1 Refinement** in the GUI or `--octree` in CLI automatically builds a surface-conforming 3D `2:1` Sparse Brick Octree with Dynamic Wake AMR that resolves an equivalent `512×256×256` virtual boundary layer in ~430–450 MiB VRAM.

---

## 6. Windows 10 / 11 (`.msi`, Winget, `.zip`)

- **Installer (`.msi`):** Download `GaleCFD-1.2.1-x86_64.msi` from [Releases](https://github.com/Gak88/GaleCFD/releases) and double-click to install to `Program Files\GaleCFD` with Start Menu shortcut & `PATH` registration.
- **Winget manifest:** [`packaging/windows/winget.yaml`](../packaging/windows/winget.yaml) (`winget install GaleCFD.GaleCFD`).
- **Portable `.zip`:** Extract `galecfd-1.2.1-x86_64-windows.zip` anywhere and run `galecfd.exe`. Requires an up-to-date Vulkan or DirectX 12 GPU driver.

---

## 7. macOS (Apple Silicon & Intel `.dmg`, Homebrew)

- **Disk Image (`.dmg`):** Download `GaleCFD-1.2.1-arm64.dmg` (Apple Silicon) or `GaleCFD-1.2.1-x86_64.dmg` (Intel), open it, and drag **GaleCFD.app** into **Applications** (Metal GPU backend enabled automatically).
- **Homebrew Cask:** [`packaging/homebrew/galecfd.rb`](../packaging/homebrew/galecfd.rb):
  ```bash
  brew install --cask packaging/homebrew/galecfd.rb
  ```

---

## 8. Building from Source and CAD Integrations

### Build Native Binary
```bash
git clone https://github.com/Gak88/GaleCFD.git
cd GaleCFD
cargo run --release --bin galecfd
```

### Reporting Bugs & Diagnostic Logs
GaleCFD automatically writes runtime logs (`galecfd.log`) and panic crash dumps (`crash-*.log`) on desktop:
- **Linux:** `~/.local/state/galecfd/galecfd.log`
- **Windows:** `%LOCALAPPDATA%\GaleCFD\logs\galecfd.log`
- **macOS:** `~/Library/Logs/GaleCFD/galecfd.log`

You can also click **Save Log** or **Report Bug** directly inside the GUI sidebar.

### CAD Integrations
- **FreeCAD Workbench / Macro:** [`integrations/freecad/README.md`](../integrations/freecad/README.md)
- **Blender 4.2+ Extension (N-Sidebar):** [`integrations/blender/README.md`](../integrations/blender/README.md)
- **CADCraft 2D/3D + MCP Bridge:** [`integrations/cadcraft/README.md`](../integrations/cadcraft/README.md)
