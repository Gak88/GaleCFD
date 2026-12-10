# `galecfd-geo`

Pure-CPU CAD/mesh processing and parallel Flat Linear BVH signed-distance-field (SDF) voxelizer with zero GPU or GUI dependencies:

- Importers: Binary/ASCII `.stl`, `.obj`, `.3mf` (recursive `<components>` and Production Extension `p:path`), `.step`/`.iges`, `.dxf` (R12–R2018), `.svg` with Eberly hole-bridging ear-clipping 3D extrusion.
- 17 built-in procedural aerodynamic and internal cooling presets.
- Multi-body composite SDF voxelization with `body_id` tagging, sub-cell BVH exact surface normals, and thin-baffle ray-segment intersection queries.
