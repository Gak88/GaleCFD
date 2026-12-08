# GaleCFD Julia ccall SDK
module GaleCFD

export GaleAtmosphere, GaleFluid, GaleForces, atmosphere, fluid, fanger_pmv

struct GaleAtmosphere
    altitude_km::Cdouble
    temperature_k::Cdouble
    pressure_pa::Cdouble
    density_kg_m3::Cdouble
    speed_of_sound_ms::Cdouble
    dynamic_viscosity_pa_s::Cdouble
    mean_free_path_m::Cdouble
    molar_mass_kg_kmol::Cdouble
    gamma::Cdouble
end

struct GaleFluid
    density_kg_m3::Cdouble
    dynamic_viscosity_pa_s::Cdouble
    kinematic_viscosity_m2_s::Cdouble
    speed_of_sound_ms::Cdouble
    gamma::Cdouble
    molar_mass_kg_kmol::Cdouble
    mean_free_path_m::Cdouble
end

struct GaleForces
    step::UInt64
    drag_n::Cdouble; lift_n::Cdouble; side_n::Cdouble
    moment_x_nm::Cdouble; moment_y_nm::Cdouble; moment_z_nm::Cdouble
    cd::Cdouble; cl::Cdouble; cs_side::Cdouble
    reynolds::Cdouble; mach::Cdouble; mass_drift_pct::Cdouble
    bad_cells::UInt32
end

const LIB = get(ENV, "GALECFD_LIB", "libgalecfd_ffi")

function atmosphere(alt_km::Real, solar::Integer=1)
    out = Ref{GaleAtmosphere}()
    rc = ccall((:galecfd_atmosphere_eval, LIB), Cint, (Cdouble, Cint, Ref{GaleAtmosphere}), alt_km, solar, out)
    rc == 0 || error("galecfd_atmosphere_eval failed ($rc)")
    return out[]
end

function fluid(preset_id::Integer, temp_c::Real, pressure_pa::Real=101325.0)
    out = Ref{GaleFluid}()
    rc = ccall((:galecfd_fluid_eval, LIB), Cint, (Cint, Cdouble, Cdouble, Ref{GaleFluid}), preset_id, temp_c, pressure_pa, out)
    rc == 0 || error("galecfd_fluid_eval failed ($rc)")
    return out[]
end

function fanger_pmv(met::Real, clo::Real, ta::Real, tr::Real, vel::Real, rh::Real)
    pmv = Ref{Cdouble}(0.0); ppd = Ref{Cdouble}(0.0)
    rc = ccall((:galecfd_fanger_pmv_eval, LIB), Cint,
               (Cdouble, Cdouble, Cdouble, Cdouble, Cdouble, Cdouble, Ref{Cdouble}, Ref{Cdouble}),
               met, clo, ta, tr, vel, rh, pmv, ppd)
    rc == 0 || error("galecfd_fanger_pmv_eval failed ($rc)")
    return (pmv[], ppd[])
end

end
