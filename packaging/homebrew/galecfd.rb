cask "galecfd" do
  version "1.0.0"

  on_arm do
    sha256 "cf8053ecd7d89abc50c90ff480a26bea1672c0838cbbd61bbb43aa27c4e240e0"
    url "https://github.com/Gak88/GaleCFD/releases/download/v#{version}/GaleCFD-#{version}-arm64.dmg"
  end

  on_intel do
    sha256 "d5baadbacdcc9ca0052b153926e6afb64576da4b88cf04e43b335577af4f49a0"
    url "https://github.com/Gak88/GaleCFD/releases/download/v#{version}/GaleCFD-#{version}-x86_64.dmg"
  end

  name "GaleCFD"
  desc "Real-time 3D GPU Lattice Boltzmann Virtual Wind Tunnel & Cooling Fan CFD"
  homepage "https://github.com/Gak88/GaleCFD"

  app "GaleCFD.app"
  binary "#{appdir}/GaleCFD.app/Contents/MacOS/galecfd"
end
