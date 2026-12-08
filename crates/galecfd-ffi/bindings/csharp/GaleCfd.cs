// GaleCFD C# / .NET P/Invoke SDK (SolidWorks / Rhino Grasshopper / Unity compatible)
using System;
using System.Runtime.InteropServices;

namespace GaleCfd
{
    [StructLayout(LayoutKind.Sequential)]
    public struct GaleAtmosphere
    {
        public double AltitudeKm, TemperatureK, PressurePa, DensityKgM3;
        public double SpeedOfSoundMs, DynamicViscosityPaS, MeanFreePathM, MolarMassKgKmol, Gamma;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct GaleFluid
    {
        public double DensityKgM3, DynamicViscosityPaS, KinematicViscosityM2S;
        public double SpeedOfSoundMs, Gamma, MolarMassKgKmol, MeanFreePathM;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct GaleForces
    {
        public ulong Step;
        public double DragN, LiftN, SideN, MomentXNm, MomentYNm, MomentZNm;
        public double Cd, Cl, CsSide, Reynolds, Mach, MassDriftPct;
        public uint BadCells;
    }

    public static class Native
    {
        private const string Lib = "galecfd_ffi";

        [DllImport(Lib)] public static extern uint galecfd_version_major();
        [DllImport(Lib)] public static extern uint galecfd_version_minor();
        [DllImport(Lib)] public static extern uint galecfd_version_patch();
        [DllImport(Lib)] public static extern int galecfd_atmosphere_eval(double altKm, int solar, out GaleAtmosphere o);
        [DllImport(Lib)] public static extern int galecfd_fluid_eval(int preset, double tempC, double pressurePa, out GaleFluid o);
        [DllImport(Lib)] public static extern int galecfd_fanger_pmv_eval(double met, double clo, double ta, double tr, double vel, double rh, out double pmv, out double ppd);
        [DllImport(Lib)] public static extern IntPtr galecfd_sim_create_preset(int preset, uint nx, uint ny, uint nz, double uPhys, double lPhys, double reOverride);
        [DllImport(Lib)] public static extern int galecfd_sim_step(IntPtr h, uint steps);
        [DllImport(Lib)] public static extern int galecfd_sim_sample_forces(IntPtr h, out GaleForces f);
        [DllImport(Lib)] public static extern int galecfd_sim_read_macro(IntPtr h, [Out] float[] buf, UIntPtr maxFloats);
        [DllImport(Lib)] public static extern void galecfd_sim_destroy(IntPtr h);
    }
}
