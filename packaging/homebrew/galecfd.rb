cask "galecfd" do
  version "1.0.0"

  on_arm do
    sha256 "REPLACE_WITH_ARM64_DMG_SHA256"
    url "https://github.com/Gak88/GaleCFD/releases/download/v#{version}/GaleCFD-#{version}-arm64.dmg"
  end

  on_intel do
    sha256 "REPLACE_WITH_X86_64_DMG_SHA256"
    url "https://github.com/Gak88/GaleCFD/releases/download/v#{version}/GaleCFD-#{version}-x86_64.dmg"
  end

  name "GaleCFD"
  desc "Real-time 3D GPU Lattice Boltzmann Virtual Wind Tunnel & Cooling Fan CFD"
  homepage "https://github.com/Gak88/GaleCFD"

  app "GaleCFD.app"
  binary "#{appdir}/GaleCFD.app/Contents/MacOS/galecfd"
end
