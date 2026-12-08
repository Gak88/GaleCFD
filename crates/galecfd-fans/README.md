# `galecfd-fans`

Zero-dependency pure-Rust library of 50+ axial cooling fans, radial blowers, and CPAP turbines with:

- Standard & custom piecewise-linear $P\text{–}Q$ characteristic curves (preserving axial stall dips).
- Affinity scaling for PWM duty cycles (`20%–100%`) and fluid density $\Delta P(\rho, Q) = \Delta P_0(Q)\cdot(\rho/\rho_{\text{ref}})$.
- Multi-port internal flow definitions (`FanPort`, `FanPortRole::Intake` / `Exhaust`, `FlowAxis`, `InternalFlowConfig`).
