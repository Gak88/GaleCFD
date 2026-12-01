cask "galecfd" do
  version "1.0.2"

  on_arm do
    sha256 "00d7e0256d86a1e334d7dc1b235168389b850f0e92ad4e9cdd57450e45a52aa2"
    url "https://github.com/Gak88/GaleCFD/releases/download/v#{version}/GaleCFD-#{version}-arm64.dmg"
  end

  on_intel do
    sha256 "eddf66436592a086c5fa73afbeea44bbbbada26a8f72e4886672880be669cace"
    url "https://github.com/Gak88/GaleCFD/releases/download/v#{version}/GaleCFD-#{version}-x86_64.dmg"
  end

  name "GaleCFD"
  desc "Real-time 3D GPU Lattice Boltzmann Virtual Wind Tunnel & Cooling Fan CFD"
  homepage "https://github.com/Gak88/GaleCFD"

  app "GaleCFD.app"
  binary "#{appdir}/GaleCFD.app/Contents/MacOS/galecfd"
end
