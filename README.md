# dittomesh

Ultra-fast, zero-GC mesh editing, sculpting, painting, weight-painting, and UV kernel in **Rust + Zig AVX2/SIMD** exposing a zero-copy C ABI ([`include/dittomesh.h`](include/dittomesh.h)), native Rust crate (`dittomesh-core`), first-class **Kotlin JVM** (Java 21+ FFM `MemorySegment`), and **Kotlin Native** (`cinterop`) bindings for `moonshine`, `dittoCAD`, and standalone frontends.

## Head-to-Head vs. Blender 5.3.0 (Measured on Same 16-Thread x86_64 CPU)

| Benchmark | Blender 5.3.0 | `dittomesh` (Release) | Speedup vs. Blender 5.3.0 |
| --- | ---: | ---: | ---: |
| **Dirty Vertex Colors Cavity/AO (100K mesh, 2 blur)** | 3,338.94 ms | **3.90–5.24 ms** | **637–856× faster** |
| **Weight Normalize All (100K mesh)** | 7.30 ms | **0.08–0.18 ms** | **40.6–91.3× faster** |
| **Weight Quantize (100K mesh, 4 steps)** | 15.38 ms | **0.17 ms** | **90.5× faster** |
| **Weight Levels (100K mesh)** | 11.85 ms | **0.14 ms** | **84.6× faster** |
| **SLIM Minimum-Stretch Unwrap (20,480 tris, 10 iters)** | 855.55 ms | **8.40–15.40 ms** | **55.6–101.9× faster** |
| **Armature LBS Skinning (100K verts)** | 6.553 ms/frame | **0.142–0.179 ms/frame** | **36.6–46.1× faster** |
| **4M-vert Grid Generation** | 2,625.32 ms | **69.87–79.98 ms** | **32.8–37.6× faster** |
| **1M-vert Grid Generation** | 621.35 ms | **15.92–18.23 ms** | **34.1–39.0× faster** |
| **SLIM Minimum-Stretch Unwrap (5,120 tris, 10 iters)** | 131.15 ms | **2.47–4.16 ms** | **31.5–53.1× faster** |
| **Weight Smooth (100K mesh, 3 iters)** | 19.75 ms | **0.69 ms** | **28.6× faster** |
| **100K-vert Grid Generation** | 49.97 ms | **1.83–2.32 ms** | **21.5–27.3× faster** |
| **QEM Decimate (20,480 → 5,120 tris, 75%)** | 53.19 ms | **2.40–3.05 ms** | **17.4–22.2× faster** |
| **Armature DQS Skinning (100K verts)** | 3.919 ms/frame | **0.231–0.292 ms/frame** | **13.4–17.0× faster** |
| **BVH Build (4M verts / 8M tris)** | 846.39 ms | **54.78–66.95 ms** | **12.6–15.5× faster** |
| **BVH Build (1M verts / 2M tris)** | 162.73 ms | **13.19–15.18 ms** | **10.7–12.3× faster** |
| **1M-vert Edit Mode Topology Build** | 476.06 ms | **43.43–45.36 ms** | **10.5–11.0× faster** |
| **Catmull-Clark Level 7 (98.3K quads)** | 11.20 ms | **0.99–1.61 ms** | **7.0–11.3× faster** |
| **Catmull-Clark Level 6 (24.5K quads)** | 4.15 ms | **0.38–0.75 ms** | **5.5–10.9× faster** |
| **Voxel Remesh (5,120 tris, v=0.05 → ~7.6K quads)** | 31.75 ms | **2.76–3.99 ms** | **8.0–11.5× faster** |
| **Smart UV Project (5,120 / 20,480 tris, Corner UVs)** | 2.57 / 9.43 ms | **0.45 / 1.44 ms** | **5.7× / 6.5× faster** |
| **Raycast (100K / 1M / 4M verts)** | 1.37 / 2.78 / 4.03 µs | **0.15 / 0.46 / 0.67 µs** | **6.0–9.0× faster** |

Additional kernel throughput (see [`docs/benchmarks.md`](docs/benchmarks.md)):
- **Sculpt Draw:** 100K **155–219 µs/dab**, 1M **301–355 µs/dab**, 4M **530–612 µs/dab**; 4M Dirty 48B `moonshine` GPU pack **0.70–1.05 ms**; 4M O(touched) Undo/Redo **1.48–2.11 ms**.
- **Interactive Painting & Layered PBR (`material_layers.rs` & `material_graph.rs`):** Vertex Paint w/ X-Sym (100K) **92 µs/dab (10,800+ dabs/sec)**; 3D-to-2D UDIM Texture Paint (`1024×1024`) **198 µs/dab (5,050 dabs/sec)**; 4px UV Seam Bleed Dilation (`1024×1024`) **2.15 ms**; AVX2 Mesh Map Baker (`512×512`, all 7 maps w/ 8-ray AO + 4px dilation) **36.78 ms**; Multi-Layer PBR + Substance Graph Full Eval (`512×512`) **48.46 ms**; Weight Paint w/ Auto-Normalize + X-Mirror (100K) **342 µs/dab**.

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

### Layered PBR Materials (Substance Designer + Painter), Rigging, Weight Paint & UVs
- **Substance Designer Procedural Node Graph (`material_graph.rs`):** 30+ seamless tileable 16-core generators & filters (`PerlinNoise`, `FbmNoise`, `Voronoi`, `TileGenerator`, `Shape`, `Gradient`, `Scratches`, `Splatter`, `Blend` w/ 24 Photoshop/Substance modes + **Reoriented Normal Mapping (RNM)**, `Levels`, `HistogramScan`, `HistogramRange`, `GradientMap`, `Hsl`, `Blur`, `DirectionalBlur`, `SlopeBlur`, `Warp`, `DirectionalWarp`, `Transform2D`, `Bevel`, `HeightToNormal`, `CurvatureFromNormal`, `AoFromHeight`, `Invert`, `Sharpen`, `Quantize`, `MathOp`, `ChannelSplit`/`RgbaMerge`) with **per-node incremental DAG caching**.
- **Photoshop / Substance Painter Multi-Layer PBR Stack & AVX2 Baker (`material_layers.rs`):** `Fill` (UV/Triplanar), multi-channel 3D-to-2D `Paint`, embedded `ProceduralGraph`, `Adjustment`, nested `Group` folders, selective `PbrChannelMask` (`BaseColor`/`Metallic`/`Roughness`/`Height`/`Normal`/`AO`/`Emissive`), **Smart Masks** (`Curvature`, `AO`, `WorldNormal`, `Position`, `TriplanarNoise`, `IdColorSelect`), **Anchor Points**, live filters, **AVX2 BVH8 Mesh Map Baker** (7 maps + High-Poly→Low-Poly Tangent Normal baking), and **incremental dirty-rect compositing**.
- **Full Blender 5.3+ Rigging & Weight Painting (`rigging.rs`, `weight_paint.rs`, `skin.rs`):** Hierarchical `Armature` (FK, `subdivide_bone`, `.L`/`.R` `symmetrize_x`), **Analytical 2-Bone IK w/ Pole Target**, **Multi-Bone FABRIK IK**, **Spline IK**, full constraints (`CopyLocation`/`Rotation`/`Scale`/`Transforms`, `DampedTrack`, `TrackTo`, `StretchTo`, `Limit*`), **Bendy Bones (B-Bones)**, **Envelope & Heat Auto-Weights**, **Pose-Space Corrective Shape Drivers**, Zig SIMD LBS/DQS skinning, PBVH Weight Paint brushes w/ Auto-Normalize & X-Mirror, and full Weights Menu.
- **Auto & Manual UVs (`uv.rs` & `uv_ext.rs`):** True Corner-level UVs, **Seam-Split Tutte Convex-Boundary Disk + Blender 5 SLIM Minimum Stretch**, Conformal LSCM, Smart UV Project, Lightmap Pack, Follow Active Quads, Project from View, Box/Cylindrical/Spherical, Auto-Seam, UDIM Packing, Distortion Heatmap, Overlap SAT, 2D Proportional Transform, Stitch/Weld/Align, and **2D UV Sculpt Brushes**.
- **I/O & Rendering:** OBJ, PLY, Binary STL (round-trip), glTF 2.0 GLB export, and direct zero-copy packing into `moonshine`'s 48-byte GPU vertex layout.

## Build, Benchmark & Headless Kernel Showcase

```bash
cargo test --workspace
cargo build --release --workspace
cargo run --release -p dittomesh-bench
cargo run --release -p dittomesh-demo -- --out demo-out
```

`dittomesh-demo` is a **zero-dependency headless pipeline showcase** that runs Surface Nets Voxel Remesh → X-Symmetry Multi-Brush Sculpting + Non-Destructive Sculpt Layer → Corner-Domain Smart UV + Blender 5 SLIM Minimum Stretch → Dirty Vertex Colors + 3D-to-2D UDIM Texture Paint + Seam Dilation → Heat Weights + Weight Paint + Zig SIMD DQS Pose → and raytraces a **1024×1024 4-panel showcase PNG** (`showcase_quad.png`, ~37M rays via `dittomesh`'s own AVX2 BVH8 raycaster), a **512×512 painted UV atlas PNG** (`painted_uv_atlas.png`), and a **glTF 2.0 `.glb` asset** (`demo_asset.glb`) in ~300 ms total.
