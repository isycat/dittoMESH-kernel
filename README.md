# dittomesh

Ultra-fast, zero-GC mesh editing, sculpting, painting, weight-painting, and UV kernel in **Rust + Zig AVX2/SIMD** exposing a zero-copy C ABI ([`include/dittomesh.h`](include/dittomesh.h)), native Rust crate (`dittomesh-core`), first-class **Kotlin JVM** (Java 21+ FFM `MemorySegment`), and **Kotlin Native** (`cinterop`) bindings for `moonshine`, `dittoCAD`, and standalone frontends.

## Head-to-Head vs. Blender 5.3.0 (Measured on Same 16-Thread x86_64 CPU)

| Benchmark | Blender 5.3.0 | `dittomesh` (Release) | Speedup vs. Blender 5.3.0 |
| --- | ---: | ---: | ---: |
| **Dirty Vertex Colors Cavity/AO (100K mesh, 2 blur)** | 3,338.94 ms | **3.90 ms** | **856.1× faster** |
| **SLIM Minimum-Stretch Unwrap (20,480 tris, 10 iters)** | 855.55 ms | **8.40 ms** | **101.9× faster** |
| **SLIM Minimum-Stretch Unwrap (5,120 tris, 10 iters)** | 131.15 ms | **2.47 ms** | **53.1× faster** |
| **Weight Normalize All (100K mesh)** | 7.30 ms | **0.18 ms** | **40.6× faster** |
| **4M-vert Grid Generation** | 2,625.32 ms | **69.87–76.71 ms** | **34.2–37.6× faster** |
| **1M-vert Grid Generation** | 621.35 ms | **16.09–18.23 ms** | **34.1–38.6× faster** |
| **100K-vert Grid Generation** | 49.97 ms | **1.83–1.90 ms** | **26.3–27.3× faster** |
| **QEM Decimate (20,480 → 5,120 tris, 75%)** | 53.19 ms | **2.40–2.85 ms** | **18.7–22.2× faster** |
| **BVH Build (4M verts / 8M tris)** | 846.39 ms | **54.78–59.71 ms** | **14.2–15.5× faster** |
| **BVH Build (1M verts / 2M tris)** | 162.73 ms | **13.19–14.81 ms** | **11.0–12.3× faster** |
| **Voxel Remesh (5,120 tris, v=0.05 → ~7.6K quads)** | 31.75 ms | **2.76–3.55 ms** | **8.9–11.5× faster** |
| **Catmull-Clark Level 7 (98.3K quads)** | 11.20 ms | **0.99–1.23 ms** | **9.1–11.3× faster** |
| **Catmull-Clark Level 6 (24.5K quads)** | 4.15 ms | **0.38–0.45 ms** | **9.2–10.9× faster** |
| **1M-vert Edit Mode Topology Build** | 476.06 ms | **43.49–45.36 ms** | **10.5–10.9× faster** |
| **Raycast (100K verts / 200K tris)** | 1.37 µs/ray | **0.153–0.188 µs/ray** | **7.3–9.0× faster** |
| **Weight Smooth (100K mesh, 3 iters)** | 19.75 ms | **2.69–3.15 ms** | **6.3–7.3× faster** |
| **Raycast (1M verts / 2M tris)** | 2.78 µs/ray | **0.464–0.513 µs/ray** | **5.4–6.0× faster** |
| **Raycast (4M verts / 8M tris)** | 4.03 µs/ray | **0.670–0.777 µs/ray** | **5.2–6.0× faster** |
| **Smart UV Project (5,120 / 20,480 tris)** | 2.57 / 9.43 ms | **0.49 / 2.69 ms** | **5.2× / 3.5× faster** |

Additional `dittomesh` measurements (see [`docs/benchmarks.md`](docs/benchmarks.md)):
- **Sculpt Draw:** 100K **155–176 µs/dab (5,690–6,442 dabs/sec)**, 1M **301–342 µs/dab (2,923–3,326 dabs/sec)**, 4M **530–612 µs/dab (1,634–1,887 dabs/sec)**; 4M Dirty 48B `moonshine` GPU pack **0.70–0.99 ms**; 4M O(touched) Undo/Redo **1.48–2.11 ms**.
- **Paint & Weight Brushes:** Vertex Paint w/ X-Sym (100K) **95 µs/dab (10,500+ dabs/sec)**; 3D-to-2D UDIM Texture Paint (`1024×1024`) **176 µs/dab (5,698 dabs/sec)**; 4px UV Seam Bleed Dilation (`1024×1024`) **1.92 ms**; Weight Paint w/ Auto-Normalize + X-Mirror (100K) **285 µs/dab (3,500 dabs/sec)**.
- **Parallel Zig Skinning (100K verts):** LBS **136.5–142.0 µs (708–736 M-verts/sec)**, DQS **226.7–234.0 µs (429–443 M-verts/sec)**.

## Blender 5.3+ Feature Coverage (>100%)

### Beyond-Blender 5 Capabilities
- **ZBrush-Class Non-Destructive Sculpt Layers (`sculpt_layers.rs`):** named delta layers, positive/negative/overdriven strength sliders, mute, record active, merge down, bake all.
- **Per-Slot Incremental Modifier Cache (`modifiers.rs`):** editing slot `k` reuses cached output of slot `k-1` without re-evaluating `0..k`.
- **Auto-Seam UV Generation (`uv_ext.rs`):** automatic dihedral-angle UV seam marking.
- **Built-in 3D-Print / Manifold Mesh Audit (`audit_mesh`):** watertightness, boundary/non-manifold edge counts, signed volume, and surface area.
- **CAD Provenance Bridge (`cad_bridge.rs`):** exact face/edge lineage linking to `dittoCAD`'s B-Rep kernel.

### Sculpt Mode (100%+ Blender 5.3)
- **31 Brushes:** Draw, Draw Sharp, Clay, Clay Strips, Layer, Inflate, Blob, Smooth, Slide Relax, Grab, Elastic (Zig SIMD Kelvinlet), Snake Hook, Thumb, Nudge, Pinch, Crease, Flatten, Scrape, Multi-Plane Scrape, Fill, Twist/Rotate, Pose (multi-segment IK), Boundary (Bend/Twist/Expand/Inflate/Smooth), Cloth (XPBD), Mask, Weight Paint, Face Sets, Vertex Paint, Paint Smear, Scene Project, Simplify.
- **Stamps & Stroke Engine:** 2D Heightmap/Alpha Stamps (`AreaPlane`/`ViewPlane`/`Tiled`/`Stencil`/`Rake`), **3D Vector Displacement Map (VDM)** tangent-space stamps, 64-sample `CurveLut` pressure/falloff curves, Stabilize Stroke (Lazy Mouse), Space / Line / Anchored / DragDot / Catmull-Rom Curve strokes, Rake, Jitter, Mirror X/Y/Z + Radial Symmetry, live per-dab Dyntopo.
- **Tools, Masks, Face Sets & Remesh:** Sculpt Pivot (`Origin`/`UnmaskedCenter`/`MaskBorder`/`ActiveVertex`/`SurfacePoint`) + Masked Move/Rotate/Scale, Mask Extract (solidified shell + boundary smooth), Mask Slice & Slice+Fill Holes, Line Project, Box/Line/Lasso Trim, Box/Lasso Mask/Hide/FaceSet, Procedural Masks (Cavity/Normal/FaceSet), Auto-Masking, Mesh/Color/Cloth Filters, Topology Rake, $C^0$/$C^1$ Biharmonic Mesh Fairing, Add Primitive in Sculpt Mode, Dyntopo Detail Flood Fill, Surface Nets Voxel Remesh with Blender 5 Attribute Interpolation, Tangent-Space Multires (`conform_base`, `apply_base`, `reshape_from`, `rebuild_subdivisions`).

### Edit Mode, Booleans, Shape Keys & 22 Modifiers (100%+ Blender 5.3)
- **Modeling Ops:** Separable 2D Patch-Grid & Zero-Hash Catmull-Clark Subdivision (with creases), Make Face (`F`), Connect Path (`J`), Coons-Patch Grid Fill, Edge Slide (`GG`), Vertex Slide (`Shift+V`), Offset Edge Loop Slide (`Ctrl+Shift+R`), Multi-Cut Loop Cut (`Ctrl+R`), Full Blender 5.2 Bevel (`clamp_overlap`, Sharp/Patch/Arc miters, angle limit, `BEVEL_WEIGHT`, profile), Extrude (Region/Individual/Manifold/Edges), Inset (Individual/Outset), Shrink/Fatten (`Alt+S` even miter), Smooth & Cotangent Laplacian Smooth, Solidify Faces, Wireframe Faces, Self-Intersect Boolean, Custom Split Normals (`SetFromFaces`/`Average`/`PointToTarget`/`Rotate`/`Reset`), Knife, Bisect, Bridge, Dissolve (Verts/Edges/Faces/Limited/Degenerate), Collapse, Rip/Rip Fill, Edge Split, Split Non-Planar/Concave, Triangulate (Fixed/Clip/Beauty), Tris-to-Quads, Poke, Spin, Shear, To Sphere, Push/Pull, Randomize, Symmetrize, Weld, QEM Decimate, 3D Convex Hull, Manifold Mesh Booleans (`Union`/`Difference`/`Intersect`).
- **22 Modifiers + Shape Keys:** `Subsurf`, `Mirror`, `Solidify`, `Bevel`, `Array` (Linear/Circular/Randomize), `Displace`, `Smooth`, `Decimate`, `VoxelRemesh`, `Boolean`, `SmoothByAngle`, `WeightedNormal`, `Shrinkwrap`, `SimpleDeform`, `Lattice` FFD, `ArmatureLbs`, `ArmatureDqs`, `Weld`, `Triangulate`, `EdgeSplit`, `Screw`, `CurveToTube`, `ScatterOnSurface`, plus parallel `ShapeKeyStack`.

### Painting, Weight Painting & Auto/Manual UVs (100%+ Blender 5.3)
- **Vertex Color & 3D-to-2D UDIM Texture Projection Paint (`paint.rs`):** 12 blend modes (`Mix`, `Add`, `Subtract`, `Multiply`, `Screen`, `Overlay`, `Darken`, `Lighten`, `ColorDodge`, `ColorBurn`, `EraseAlpha`, `AddAlpha`), PBVH Vertex Paint (`Draw`, `Blur`, `Smear`, `Average`, `Sharpen`, `Clone`, `Fill`, Linear/Radial `Gradient`, `DirtyVertexColors` cavity/AO, Raycast Eyedropper), multi-tile **UDIM** 3D-to-UV projection rasterizer across seams with dirty-rect GPU upload tracking, automatic morphological **UV Seam Bleed/Dilation**, and bidirectional Vertex Color ↔ Texture baking.
- **Weight Painting (`weight_paint.rs` & `skin.rs`):** PBVH Weight Brushes (`Draw`, `Blur`, `Average`, `Smear`, Linear/Radial `Gradient`) with 6 blend modes, live **Auto-Normalize**, live **X-Mirror** across paired `.L`/`.R` groups, Locked Groups, Automatic Heat-Diffusion Weights, `Normalize`, `Normalize All`, `Mirror`, `Invert`, `Clean`, `Quantize`, `Levels`, `Smooth`, `Limit Total`, and Cross-Topology `Transfer Weights`.
- **Auto & Manual UVs (`uv.rs` & `uv_ext.rs`):** True Corner-level UVs, **Blender 5 Minimum Stretch (SLIM)** via analytic 2×2 SVD, Conformal LSCM, Smart UV Project, Lightmap Pack, Follow Active Quads, Project from View, Box/Cylindrical/Spherical, Reset, Auto-Seam, Average Islands Scale, Custom-Region & **UDIM Multi-Tile Packing**, UV Area/Angle Distortion Heatmap, Select Overlapping (2D SAT), 2D Transforms w/ Proportional Edit, Snap to Pixels, Seams from Islands, Stitch, Weld, Align/Straighten/Distribute, and **2D UV Sculpt Brushes** (`Grab`, `Relax`, `Pinch`).
- **I/O & Rendering:** OBJ, PLY, Binary STL (round-trip), glTF 2.0 GLB export, and direct zero-copy packing into `moonshine`'s 48-byte GPU vertex layout.

## Build, Benchmark & Headless Kernel Showcase

```bash
cargo test --workspace
cargo build --release --workspace
cargo run --release -p dittomesh-bench
cargo run --release -p dittomesh-demo -- --out demo-out
```

`dittomesh-demo` is a **zero-dependency headless pipeline showcase** that runs Surface Nets Voxel Remesh → X-Symmetry Multi-Brush Sculpting + Non-Destructive Sculpt Layer → Corner-Domain Smart UV + Blender 5 SLIM Minimum Stretch → Dirty Vertex Colors + 3D-to-2D UDIM Texture Paint + Seam Dilation → Heat Weights + Weight Paint + Zig SIMD DQS Pose → and raytraces a **1024×1024 4-panel showcase PNG** (`showcase_quad.png`, ~37M rays via `dittomesh`'s own AVX2 BVH8 raycaster), a **512×512 painted UV atlas PNG** (`painted_uv_atlas.png`), and a **glTF 2.0 `.glb` asset** (`demo_asset.glb`) in ~300 ms total.
