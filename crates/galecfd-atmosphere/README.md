# `galecfd-atmosphere`

Zero-dependency pure-Rust Earth atmosphere model covering **0 to 1,500 km**:

- **0–86 km:** Exact 7-layer **ISA / GOST 4401-81** model over geopotential altitude.
- **86–1,500 km:** Fritsch–Carlson monotone PCHIP splines fitted to US76 / NRLMSISE-00 / GOST R 25645.166 profiles across 6 species (`N2`, `O2`, `O`, `Ar`, `He`, `H`) and 3 solar activity levels (`Low`, `Nominal`, `High`).
- **Flow-Regime Classification:** Mean free path $\lambda_{\text{mfp}}$, Knudsen number $Kn = \lambda_{\text{mfp}} / L_{\text{ref}}$, and automatic regime classification (`Continuum`, `SlipFlow`, `Transitional`, `FreeMolecular`).

## Usage

```rust
use galecfd_atmosphere::{earth_atmosphere, SolarActivity};

let state = earth_atmosphere(400.0, SolarActivity::Nominal);
println!("400 km: rho={:.3e} kg/m^3, T={:.1} K, Kn(1m)={:.2e} ({:?})",
    state.density_kg_m3, state.temperature_k, state.knudsen_number(1.0), state.flow_regime(1.0));
```
