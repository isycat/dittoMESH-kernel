# dittomesh

Ultra-fast, zero-GC mesh editing and sculpting kernel in **Rust + Zig AVX2/SIMD** exposing a zero-copy C ABI ([`include/dittomesh.h`](include/dittomesh.h)), native Rust crate (`dittomesh-core`), first-class **Kotlin JVM** (Java 21+ FFM `MemorySegment`), and **Kotlin Native** (`cinterop`) bindings for `moonshine`, `dittoCAD`, and standalone Rust/Kotlin frontends.

## Head-to-Head vs. Blender 5.3.0 (Measured on Same 16-Thread x86_64 CPU)

| Benchmark | Blender 5.3.0 | `dittomesh` (Release) | Speedup vs. Blender 5.3.0 |
| --- | ---: | ---: | ---: |
| **1M-vert Grid Generation** | 621.35 ms | **14.99–19.74 ms** | **31.5–41.5× faster** |
| **4M-vert Grid Generation** | 2,625.32 ms | **68.19–81.20 ms** | **32.3–38.5× faster** |
| **100K-vert Grid Generation** | 49.97 ms | **1.80 ms** | **27.8× faster** |
| **QEM Decimate (20,480 → 5,120 tris, 75%)** | 53.19 ms | **2.27–2.77 ms** | **19.2–23.4× faster** |
| **BVH Build (4M verts / 8M tris)** | 846.39 ms | **76.01–119.16 ms** | **7.1–11.1× faster** |
| **1M-vert Edit Mode Topology Build** | 476.06 ms | **48.73–57.77 ms** | **8.2–9.8× faster** |
| **BVH Build (1M verts / 2M tris)** | 162.73 ms | **18.48–26.85 ms** | **6.1–8.8× faster** |
| **Voxel Remesh (5,120 tris, v=0.05 → ~7.8K quads)** | 31.75 ms | **3.74–4.44 ms** | **7.2–8.5× faster** |
| **Raycast (100K verts / 200K tris)** | 1.37 µs/ray | **0.164–0.192 µs/ray** | **7.1–8.4× faster** |
| **Raycast (1M verts / 2M tris)** | 2.78 µs/ray | **0.376–0.474 µs/ray** | **5.9–7.4× faster** |
| **Raycast (4M verts / 8M tris)** | 4.03 µs/ray | **0.627–0.973 µs/ray** | **4.1–6.4× faster** |
| **Catmull-Clark Level 7 (98.3K quads)** | 11.20 ms | **2.33–2.81 ms** | **4.0–4.8× faster** |
| **Catmull-Clark Level 6 (24.5K quads)** | 4.15 ms | **0.89–1.17 ms** | **3.5–4.7× faster** |

Additional `dittomesh` measurements (see [`docs/benchmarks.md`](docs/benchmarks.md)):
- **Sculpt Draw:** 100K **124–129 µs/dab (7,778–8,066 dabs/sec)**, 1M **276–310 µs/dab (3,222–3,627 dabs/sec)**, 4M **511–560 µs/dab (1,785–1,955 dabs/sec)**; 4M Smooth **1.29–1.59 ms**; 4M Dirty 48B `moonshine` GPU pack **0.66–0.89 ms**.
- **Parallel Zig Skinning (100K verts):** LBS **147–150 µs (669–683 M-verts/sec)**, DQS **227–233 µs (432–443 M-verts/sec)**.

## Blender 5 Feature Coverage

### Sculpt Mode (31 Brushes + Full Blender 5 Workflows)
- **31 Brushes:** Draw, Draw Sharp, Clay, Clay Strips, Layer, Inflate, Blob, Smooth, Slide Relax, Grab, Elastic (Zig SIMD Kelvinlet), Snake Hook, Thumb, Nudge, Pinch, Crease, Flatten, Scrape, Fill, Twist/Rotate, Pose (multi-segment IK chain), Boundary (Bend/Twist/Expand/Inflate/Smooth), Cloth (XPBD), Mask, Weight Paint, Face Sets, Vertex Paint, Paint Smear, **Multi-Plane Scrape**, **Scene Project (Blender 5.0)**, **Simplify**.
- **Blender 5 Stroke & Pressure Engine:** Customizable 64-sample Tablet Pressure & Falloff Curves (`CurveLut`), Stabilize Stroke (Lazy Mouse), Space / Line / Anchored / DragDot modes, Rake, Random Rotation, Jitter, 2D Alpha Stencils, Mirror X/Y/Z + Radial Symmetry, and **Live Per-Dab Dyntopo**.
- **Sculpt Tools, Auto-Masking, Face Sets & Gestures:** **Add Primitive in Sculpt Mode** (Cube/Icosphere/Cylinder/Cone/Torus with fresh Face Set), Auto-Masking (Topology, Front Faces, Face Sets, Boundary, Cavity), Global Mesh / Cloth / Color Filters, Mask Toolkit + **Mask Extract** + **Mask Slice**, Face Set Init (Loose Parts / Sharp Edges / UV Seams) + Grow/Shrink + Hide/Reveal/Invert, Box/Lasso Mask, Box/Lasso Hide, Box/Lasso Face Set, **Box Trim**, **Line Trim**, Line Project, and **$C^0$/$C^1$ Biharmonic Mesh Fairing**.
- **Topology & Multiresolution:** Parallel Surface Nets **Voxel Remesh with Blender 5 Attribute Interpolation** (preserves colors, masks, face sets, weights, UVs across remeshes), **Dyntopo**, and **Tangent-Space `(T, B, N)` Multiresolution** with **Conform Base (Blender 5.0)**, **Apply Base**, **Reshape**, and **Rebuild Subdivisions**.

### Edit Mode, Booleans, Shape Keys & 22 Modifiers
- **Direct Modeling Ops:** Zero-hash parallel Catmull-Clark Subdivision (with creases), **Make Edge/Face (`F`)**, **Connect Vertex Path (`J`)**, **Coons-Patch Grid Fill**, **Edge Slide (`GG`)**, **Multi-Cut Loop Cut (`Ctrl+R`)**, **Full Blender 5.2 Bevel** (`clamp_overlap`, Sharp/Patch/Arc miters, angle limit, per-edge weights, superellipse profile, vertex bevel), Region / Individual / Manifold / Edge Extrude, Inset (Region / Individual / Outset), Multi-Point Knife Cut, Plane Bisect (with cap), Solidify, Mirror/Symmetrize (auto-merge), Bridge Edge Loops, Dissolve (Vertices / Edges / Faces / Limited), Collapse Edges, Rip & Rip Fill, Edge Split, Fill Holes, Tris-to-Quads, Poke, Shrink/Fatten, Vertex Slide, Spin/Lathe, Duplicate/Separate/Join, Spatial-Hash Weld, Batched QEM Decimate, Shear, To Sphere, Push/Pull, Randomize, Triangulate (Fixed/Clip/Beauty), Split Non-Planar, Degenerate Dissolve, **3D Convex Hull**, Flip & Recalculate Normals Outside, Mark Sharp by Angle.
- **Selection & Proportional Editing:** Hardware-CTZ `BitSet`, Euclidean & Connected Dijkstra Proportional Editing, Smart Edge Loop (Blender 5 seam/sharp stops), Edge Ring, Linked Island, Select More/Less, Boundary/Non-Manifold Edges, Geodesic Shortest Path, Linked-Flat Coplanar Faces, Select Sharp Edges, Select by Sides, Checker Deselect.
- **Manifold Mesh Booleans (`BooleanOp`):** Quantized AVX2 `RayBvh`-accelerated Union, Difference, and Intersect (plus `cad_bridge.rs` provenance linking to `dittoCAD` for exact B-Rep CAD solids).
- **Shape Keys (`ShapeKeyStack`):** Parallel columnar Basis + named relative delta keys, weights, clamping, muting, and Bake Mix.
- **22 Non-Destructive Modifiers (`ModifierStack`):** `Subsurf`, `Mirror`, `Solidify`, `Bevel` (5.2), `Array` (5.0 Linear/Circular/Randomize), `Displace`, `Smooth`, `Decimate`, `VoxelRemesh`, `Boolean`, `SmoothByAngle` (5.0), `WeightedNormal`, `Shrinkwrap`, `SimpleDeform` (Twist/Bend/Taper/Stretch), `Lattice` FFD (5.0), `ArmatureLbs`, `ArmatureDqs`, `Weld`, `Triangulate`, `EdgeSplit`, `Screw`, `CurveToTube` (5.0), `ScatterOnSurface` (5.0).

### Future-Ready Ecosystem Core (UV, 3D Painting, Rigging, Hybrid CAD)
- 5-domain (`Vertex`, `Edge`, `Face`, `Corner`, `Mesh`) typed contiguous attribute columns (`uv0`–`uv2`, `edge_seam`, `uv_pinned`, `color0`, PBR paint layers, `skin_indices4`/`skin_weights4`, `cad_body_id`/`cad_face_id` provenance bridge for `dittoCAD`), plus direct zero-copy packing into `moonshine.render.MeshData`'s 48-byte GPU vertex format.

## Build & Run

```bash
cargo test --workspace
cargo build --release --workspace
cargo run --release -p dittomesh-bench
```
