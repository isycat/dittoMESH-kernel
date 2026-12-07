# dittomesh

Ultra-fast, zero-GC mesh editing and sculpting kernel in **Rust + Zig AVX2/SIMD** exposing a zero-copy C ABI ([`include/dittomesh.h`](include/dittomesh.h)), native Rust crate (`dittomesh-core`), first-class **Kotlin JVM** (Java 21+ FFM `MemorySegment`), and **Kotlin Native** (`cinterop`) bindings for `moonshine`, `dittoCAD`, and standalone Rust/Kotlin frontends.

## Head-to-Head vs. Blender 4.3.2 (Measured on Same 16-Thread x86_64 CPU)

| Benchmark | Blender 4.3.2 | `dittomesh` (Release) | Speedup |
| --- | ---: | ---: | ---: |
| **1M-vert Grid Generation** | 753.1 ms | **14.99 ms** | **50.2× faster** |
| **4M-vert Grid Generation** | 3,155.0 ms | **68.19 ms** | **46.3× faster** |
| **BVH Build (1M verts / 2M tris)** | 329.6 ms | **18.89 ms** | **17.4× faster** |
| **QEM Decimate (20,480 → 5,120 tris, 75%)** | 36.96 ms | **2.27 ms** | **16.3× faster** |
| **BVH Build (4M verts / 8M tris)** | 1,162.1 ms | **76.01 ms** | **15.3× faster** |
| **Voxel Remesh (5,120 tris, v=0.05 → ~7.6K quads)** | 55.76 ms | **3.74 ms** | **14.9× faster** |
| **Raycast (1M verts / 2M tris)** | 6.26 µs/ray | **0.399–0.474 µs/ray** | **13.2–15.7× faster** |
| **Catmull-Clark Level 6 (24.5K quads)** | 12.28 ms | **0.89–1.03 ms** | **11.9–13.8× faster** |
| **1M-vert Edit Mode Topology Build** | 619.7 ms | **48.73–52.35 ms** | **11.8–12.7× faster** |
| **Catmull-Clark Level 7 (98.3K quads)** | 22.04 ms | **2.33–2.52 ms** | **8.7–9.5× faster** |
| **Raycast (4M verts / 8M tris)** | 5.82 µs/ray | **0.627–0.743 µs/ray** | **7.8–9.3× faster** |
| **Raycast (100K verts / 200K tris)** | 1.46 µs/ray | **0.169–0.192 µs/ray** | **7.6–8.6× faster** |

Additional `dittomesh` measurements (see [`docs/benchmarks.md`](docs/benchmarks.md)):
- **Sculpt Draw:** 100K **124 µs/dab (8,066 dabs/sec)**, 1M **276 µs/dab (3,627 dabs/sec)**, 4M **511–560 µs/dab (1,785–1,955 dabs/sec)**; 4M Smooth **1.29 ms**; 4M Dirty 48B `moonshine` GPU pack **0.82–0.89 ms** (23× less work than full upload).
- **Parallel Zig Skinning (100K verts):** LBS **147–150 µs (669–683 M-verts/sec)**, DQS **227 µs (443 M-verts/sec)**.

## Feature Coverage

### Sculpting (28 Brushes + Filters + Auto-Masking + Tangent-Space Multires + Dyntopo + Remesh)
- **28 Brushes:** Draw, Draw Sharp, Clay, Clay Strips, Layer, Inflate, Blob, Smooth, Slide Relax, Grab, Elastic (Zig SIMD Kelvinlet), Snake Hook, Thumb, Nudge, Pinch, Crease, Flatten, Scrape, Fill, Twist/Rotate, Pose (IK pivot), Boundary, Cloth (XPBD), Mask, Weight Paint, Face Sets, Vertex Paint, Paint Smear.
- **Symmetry & Stencils:** Mirror X/Y/Z + N-fold Radial Symmetry (X/Y/Z), 6 SIMD falloff curves, 2D tangent-space alpha stencils.
- **Auto-Masking:** Topology Island, Front Faces Only (view normal), Face Sets, Boundary Edges, Mean-Curvature Cavity.
- **Filters & Gestures:** Global Mesh Filters (Inflate, Smooth, Taubin Surface Smooth, Sharpen, Sphere, Random, Relax Face Sets), Global XPBD Cloth Filter, Global Color Filter (Fill/Brightness/Contrast/Saturation/Smooth), Mask Toolkit (Clear/Fill/Invert/Smooth/Grow/Shrink), **Mask Extract** (solidified shell), **Mask Slice**, Box Mask, Line Project.
- **Topology & Hierarchy:** Parallel all-quad **Surface Nets Voxel Remesh**, **Dyntopo** local conformal refinement, and **Tangent-Space Multiresolution** (`(T, B, N)` local-frame Catmull-Clark displacement levels).

### Mesh Editing & Non-Destructive Modifiers
- **Compact `u32` Half-Edge + Cyclic Radial-Edge Topology** with parallel bulk construction and flat open-addressed edge table.
- **Modeling Ops:** Zero-hash parallel Catmull-Clark Subdivision, **Multi-Segment Superellipse Profile Bevel** (edges + vertices), Region Extrude, Face Inset, Quad Loop Cut, **Multi-Point Knife Cut**, Plane Bisect (with cap fill), Solidify/Shell, Mirror+Bisect+Weld, Bridge Edge Loops (minimum-twist), **Dissolve Edges / Limited Dissolve**, **Fill Holes**, Tris-to-Quads, Poke Faces, Shrink/Fatten, Vertex Slide, Spin/Lathe Extrude, Duplicate/Separate/Join, Delete, O(N) Spatial-Hash Merge, Batched QEM Decimation, Flip & Recalculate Normals Outside (signed volume), Mark Sharp by Angle.
- **Transforms & Selection:** SIMD 4×4 Transforms, **Proportional Editing** (Euclidean & Connected Dijkstra geodesic), Hardware-CTZ `BitSet`, Edge Loop, **Edge Ring**, Connected/Linked Island, Select More/Less, Boundary/Non-Manifold Edges, Dijkstra Geodesic Shortest Path, Linked-Flat Coplanar Faces, **Select by Trait** (tris/quads/n-gons), Checker Deselect.
- **Non-Destructive Modifier Stack (`ModifierStack`):** Live evaluable ordered pipeline (`Subsurf`, `Mirror`, `Solidify`, `Bevel`, `Array`, `Displace`, `Smooth`, `Decimate`, `VoxelRemesh`).

### Future-Ready Ecosystem Core (UV, 3D Painting, Rigging, Hybrid CAD)
- 5-domain (`Vertex`, `Edge`, `Face`, `Corner`, `Mesh`) typed contiguous attribute columns (`uv0`–`uv2`, `edge_seam`, `uv_pinned`, `color0`, PBR paint layers, `skin_indices4`/`skin_weights4`, `cad_body_id`/`cad_face_id` provenance bridge for `dittoCAD`), plus direct zero-copy packing into `moonshine.render.MeshData`'s 48-byte GPU vertex format.

## Build & Run

```bash
cargo test --workspace
cargo build --release --workspace
cargo run --release -p dittomesh-bench
```
