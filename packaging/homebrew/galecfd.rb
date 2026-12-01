cask "galecfd" do
  version "1.0.1"

  on_arm do
    sha256 "3045ccef3b86f31034bab54fe7168d725b795f9e785b6f45c466d46b1e35f431"
    url "https://github.com/Gak88/GaleCFD/releases/download/v#{version}/GaleCFD-#{version}-arm64.dmg"
  end

  on_intel do
    sha256 "001d4d549389d52cbf8ac3553b8d8a35b603f1881b817d2e922444f2391ba116"
    url "https://github.com/Gak88/GaleCFD/releases/download/v#{version}/GaleCFD-#{version}-x86_64.dmg"
  end

  name "GaleCFD"
  desc "Real-time 3D GPU Lattice Boltzmann Virtual Wind Tunnel & Cooling Fan CFD"
  homepage "https://github.com/Gak88/GaleCFD"

  app "GaleCFD.app"
  binary "#{appdir}/GaleCFD.app/Contents/MacOS/galecfd"
end
