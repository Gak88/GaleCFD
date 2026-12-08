% GaleCFD MATLAB / Simulink C-ABI Binding Wrapper
% Usage:
%   g = galecfd_matlab('/path/to/libgalecfd_ffi.so', '/path/to/galecfd.h');
%   atm = g.atmosphere(400.0, 1);
function api = galecfd_matlab(libPath, headerPath)
    if ~libisloaded('libgalecfd_ffi')
        loadlibrary(libPath, headerPath, 'alias', 'libgalecfd_ffi');
    end
    api.version = @() [calllib('libgalecfd_ffi', 'galecfd_version_major'), ...
                       calllib('libgalecfd_ffi', 'galecfd_version_minor'), ...
                       calllib('libgalecfd_ffi', 'galecfd_version_patch')];
    api.atmosphere = @(altKm, solar) evalAtmosphere(altKm, solar);
    api.fluid = @(presetId, tempC, pPa) evalFluid(presetId, tempC, pPa);
    api.unload = @() unloadlibrary('libgalecfd_ffi');
end

function out = evalAtmosphere(altKm, solar)
    s = libstruct('GaleAtmosphereC');
    rc = calllib('libgalecfd_ffi', 'galecfd_atmosphere_eval', double(altKm), int32(solar), s);
    assert(rc == 0, 'galecfd_atmosphere_eval failed (%d)', rc);
    out = struct(s);
end

function out = evalFluid(presetId, tempC, pPa)
    s = libstruct('GaleFluidC');
    rc = calllib('libgalecfd_ffi', 'galecfd_fluid_eval', int32(presetId), double(tempC), double(pPa), s);
    assert(rc == 0, 'galecfd_fluid_eval failed (%d)', rc);
    out = struct(s);
end
