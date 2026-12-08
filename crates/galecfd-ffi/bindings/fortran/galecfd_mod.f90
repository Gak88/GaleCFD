! GaleCFD Modern Fortran (iso_c_binding) SDK
module galecfd_mod
  use, intrinsic :: iso_c_binding
  implicit none

  type, bind(C) :: GaleAtmosphereC
    real(c_double) :: altitude_km, temperature_k, pressure_pa, density_kg_m3
    real(c_double) :: speed_of_sound_ms, dynamic_viscosity_pa_s, mean_free_path_m
    real(c_double) :: molar_mass_kg_kmol, gamma
  end type GaleAtmosphereC

  type, bind(C) :: GaleFluidC
    real(c_double) :: density_kg_m3, dynamic_viscosity_pa_s, kinematic_viscosity_m2_s
    real(c_double) :: speed_of_sound_ms, gamma, molar_mass_kg_kmol, mean_free_path_m
  end type GaleFluidC

  interface
    function galecfd_atmosphere_eval(alt_km, solar, out_atm) bind(C, name="galecfd_atmosphere_eval")
      import :: c_double, c_int, GaleAtmosphereC
      real(c_double), value :: alt_km
      integer(c_int), value :: solar
      type(GaleAtmosphereC), intent(out) :: out_atm
      integer(c_int) :: galecfd_atmosphere_eval
    end function galecfd_atmosphere_eval

    function galecfd_fluid_eval(preset, temp_c, p_pa, out_fl) bind(C, name="galecfd_fluid_eval")
      import :: c_double, c_int, GaleFluidC
      integer(c_int), value :: preset
      real(c_double), value :: temp_c, p_pa
      type(GaleFluidC), intent(out) :: out_fl
      integer(c_int) :: galecfd_fluid_eval
    end function galecfd_fluid_eval
  end interface
end module galecfd_mod
