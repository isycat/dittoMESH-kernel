# dittomesh Benchmarks (Head-to-Head vs. Blender 5.3.0)

Measured on the same 16-thread x86_64 Windows desktop CPU (`dittomesh-bench --release` with Rust `1.99.1` thin-LTO `opt-level=3`, Zig `0.16.0` `-OReleaseFast -mcpu=x86_64_v3` vs. **Blender 5.3.0** release `02f0899d78e3 --background --factory-startup`).

Reproduce `dittomesh` numbers with:

```bash
cargo run --release -p dittomesh-bench
```

## Head-to-Head vs. Blender 5.3.0

| Benchmark | Blender 5.3.0 | `dittomesh` | Speedup vs. Blender 5.3.0 |
| --- | ---: | ---: | ---: |
| Dirty Vertex Colors Cavity/AO (100K mesh, 2 blur) | 3,338.94 ms | **3.90–4.84 ms** | **690–856× faster** |
| Weight Quantize (100K mesh, 4 steps) | 15.38 ms | **0.14–0.17 ms** | **90.5–109.9× faster** |
| Weight Levels (100K mesh) | 11.85 ms | **0.13–0.14 ms** | **84.6–91.2× faster** |
| Weight Normalize All (100K mesh) | 7.30 ms | **0.08–0.11 ms** | **66.4–91.3× faster** |
| SLIM Minimum-Stretch Unwrap (20,480 tris, 10 iters, Global SSOR-PCG) | 855.55 ms | **85.28 ms** | **10.0× faster** |
| Skeleton LBS Skinning (100K verts) | 6.553 ms/frame | **0.141–0.174 ms/frame** | **37.7–46.5× faster** |
| 4M-vert Grid Generation | 2,625.32 ms | **69.87–74.58 ms** | **35.2–37.6× faster** |
| 1M-vert Grid Generation | 621.35 ms | **15.92–18.52 ms** | **33.6–39.0× faster** |
| SLIM Minimum-Stretch Unwrap (5,120 tris, 10 iters, Global SSOR-PCG) | 131.15 ms | **18.29 ms** | **7.2× faster** |
| Weight Smooth (100K mesh, 3 iters) | 19.75 ms | **0.54–0.57 ms** | **34.6–36.6× faster** |
| 100K-vert Grid Generation | 49.97 ms | **1.83–2.06 ms** | **24.3–27.3× faster** |
| QEM Decimate (20,480 → 5,120 tris, 75%) | 53.19 ms | **2.40–3.05 ms** | **17.4–22.2× faster** |
| Skeleton DQS Skinning (100K verts) | 3.919 ms/frame | **0.228–0.277 ms/frame** | **14.1–17.2× faster** |
| BVH Build (4M verts / 8M tris) | 846.39 ms | **54.78–58.18 ms** | **14.5–15.5× faster** |
| BVH Build (1M verts / 2M tris) | 162.73 ms | **12.52–15.18 ms** | **10.7–13.0× faster** |
| 1M-vert Edit Mode Topology Build | 476.06 ms | **42.90–45.36 ms** | **10.5–11.1× faster** |
| Catmull-Clark Level 7 (98.3K quads) | 11.20 ms | **0.99–1.35 ms** | **8.3–11.3× faster** |
| Catmull-Clark Level 6 (24.5K quads) | 4.15 ms | **0.38–0.65 ms** | **6.4–10.9× faster** |
| Voxel Remesh (5,120 tris, v=0.05 → ~7.6K quads) | 31.75 ms | **2.76–3.99 ms** | **8.0–11.5× faster** |
| Smart UV Project (5,120 / 20,480 tris, Corner UVs) | 2.57 / 9.43 ms | **0.32 / 1.09 ms** | **8.0× / 8.7× faster** |
| Raycast (100K / 1M / 4M verts) | 1.37 / 2.78 / 4.03 µs | **0.16 / 0.44 / 0.67 µs** | **6.0–8.6× faster** |

## Layered PBR, Substance Graph, Mesh Map Baking & Interactive Painting Breakdown

- **AVX2 BVH8 Mesh Map Baker (`512×512`, all 7 maps w/ 8-ray AO + shared-frontier 4px dilation):** **35.61–37.14 ms**
- **Multi-Layer PBR + Substance Designer Graph Full Eval (`512×512`, 3 layers + Smart Mask + RNM):** **45.69–52.68 ms**
- **Interactive 3D Multi-Channel Paint Dab + O(dirty) Composite (`512×512`):** **1.37–1.63 ms** (**613–730 dabs/sec** — 13.8× faster than uncached full-stack re-eval!)
- **Vertex Paint (50 PBVH dabs w/ X-Symmetry, 100K mesh):** **4.32–5.65 ms** (**86–113 µs/dab**, 8,800–11,600 dabs/sec)
- **3D-to-2D UDIM Texture Projection Paint (20 dabs on `1024×1024`):** **3.59–3.89 ms** (**180–195 µs/dab**, 5,100+ dabs/sec)
- **Morphological UV Seam Bleed Dilation (`1024×1024`, 4px margin):** **2.00–2.32 ms** (frontier-queue parallel)
- **Weight Paint (50 PBVH dabs w/ Auto-Normalize + X-Mirror, 100K mesh):** **14.46–16.31 ms** (**289–326 µs/dab**)
- **Headless Studio Showcase (`dittomesh-demo`):** Full Watertight Remesh → Sculpt Layer → 2-Island Single-Seam Tutte+SLIM UV → 7-Map AVX2 Baker → 4-Layer Triplanar Substance Designer/Painter PBR → Skeleton 2-Bone IK + DQS → 1024×1024 2×2 MSAA + 8-ray AO PBR Raytrace (~37M rays in **255.68 ms** w/ AVX2 BVH8 `any_hit`) + PNG/GLB export in **475.03 ms total**.

## Selection, Topological Traversal, Planar Split & Infinite-Line Breakdown

Measured on a **100K-Quad Grid** (`100,489 verts / 100K faces / 200K edges`) and a **20.5K-Tri Icosphere**:

| Operation | Mesh Scale | `dittomesh` (Release) |
| --- | --- | ---: |
| **Select More (`Face` domain)** | 100K quads → 10,400 selected | **0.142 ms** |
| **Mode Switch `Face → Edge` Boundary Rim** | 10K selected faces → 400 rim edges | **0.172 ms** |
| **Select By Trait (`BoundaryRim`)** | 200K edges → 1,264 rim edges | **0.274 ms** |
| **Smooth Chain Select** | 200K edges → 316-edge chain | **0.694 ms** |
| **Select Similar (`FaceArea`)** | 100K quads → 99,856 matched | **1.621 ms** |
| **Select Linked Flat / Coplanar Faces** | 100K quads → 99,856 coplanar | **5.231 ms** |
| **Closest-Point-to-Line (16-core exact)** | 20.5K tris | **0.139 ms** |
| **Infinite-Line All-Hits Intersect (`-∞..+∞`)** | 1,000 lines vs 20.5K tris (2,000 hits) | **0.921 ms (0.92 µs/line)** |
| **Watertight Ear-Clipped Planar Split** | 20.5K tris → 10,494 + 10,494 tris | **2.148 ms** |

## Calculate Normals & Blender 5.3 Menu Algorithms Breakdown

| Operation | Mesh Scale | `dittomesh` (Release) | Throughput |
| --- | --- | ---: | ---: |
| **Calculate Smooth Normals (16-core Zig CSR)** | 100K verts / 200K tris | **0.339 ms** | **589.5 M-tris/sec** |
| **Calculate Smooth Normals (16-core Zig CSR)** | 1M verts / 2M tris | **3.642 ms** | **549.1 M-tris/sec** |
| **Calculate Smooth Normals (16-core Zig CSR)** | 4M verts / 8M tris | **13.556 ms** | **590.1 M-tris/sec** |
| **Calculate Smooth Normals (cold scatter Zig SIMD)** | 100K verts / 200K tris | **0.813 ms** | **245.6 M-tris/sec** |
| **Calculate Weighted Normals (`Area × Angle`)** | 100K verts / 200K tris | **6.316 ms** | — |
| **Recalculate Normals Outside (`Shift+N`)** | 20.5K tris watertight | **12.186 ms** | — |
| **Clean Up: Make Planar Faces (2 iters)** | 100K quads | **10.532 ms** | — |
| **Face → Beautify Fill (Delaunay edge flip)** | 20.5K tris | **10.725 ms** | — |
| **Mesh → Snap to Symmetry** | 100K verts | **39.647 ms** | — |

## Sculpting, Dirty-Range Streaming & Skinning Breakdown

| Metric | 100K Verts / 200K Tris | 1M Verts / 2M Tris | 4M Verts / 8M Tris |
| --- | ---: | ---: | ---: |
| Morton PBVH build + `vert_tris` CSR | 5.22 ms | 36.52–39.34 ms | 154.09–158.99 ms |
| Quantized AVX2 BVH8 build (`TriPacket8`) | 2.13–3.49 ms | **13.73–17.42 ms** | **54.78–69.32 ms** |
| **Calculate Smooth Normals (16-core Zig CSR)** | **0.203 ms** | **2.088 ms** | **11.758 ms** |
| Quantized AVX2 BVH8 Raycast (1,000/1,000 watertight hits) | **0.153–0.222 µs/ray** | **0.496–0.608 µs/ray** | **0.694–0.781 µs/ray** |
| Sculpt Draw dab (radius 0.6 + exact normals) | **155–162 µs** (6,171–6,442/s) | **327–348 µs** (2,870–3,055/s) | **542–612 µs** (1,634–1,847/s) |
| Dirty-range 48B `moonshine` GPU pack | **45.1–53.3 µs** | **422–687 µs** | **684–953 µs** |
| Sculpt Undo / Redo (`O(touched)`) | **119–159 µs** | **529–669 µs** | **1.41–2.01 ms** |
| Sculpt Inflate + X-Symmetry (radius 1.5) | **435–571 µs** | **1.76–1.95 ms** | **5.56–6.16 ms** |
| Sculpt Smooth (CSR Zig) | **209–272 µs** | **379–581 µs** | **1.38–1.44 ms** |

- **Parallel Zig LBS Skinning (100,489 verts):** **136.5–179.3 µs/frame (560–736 M-verts/sec)**
- **Parallel Zig DQS Skinning (100,489 verts):** **226.7–249.6 µs/frame (403–443 M-verts/sec)**

### Zero-Dep Image/EXR Codecs, glTF/USD/FBX Interchange, F-Curve/NLA, Geometry Nodes & Physics (Release)

| Workload | Measured Release Time | Notes |
| --- | ---: | --- |
| **1K 16-bit PNG Encode / Decode (`image_io.rs`)** | **35.32 ms / 28.28 ms** | 1024×1024 RGBA16, zero-dep RFC 1951 DEFLATE/INFLATE |
| **512×512 Multi-Channel OpenEXR f16 (`image_io.rs`)** | **13.19 ms / 9.16 ms** | 20 PBR + custom HDR channels (10.49 MB) |
| **glTF 2.0 `.glb` Export / Import (`io_scene.rs`)** | **0.43 ms / 0.51 ms** | 20.5K tris + `Skeleton` + Skin Weights (0.74 MB) |
| **Bézier F-Curve + Multi-Track NLA (`animation.rs`)** | **0.88 ms / 10,000 evals** | **0.09 µs/eval** (exact Newton-Raphson + bisection) |
| **Geometry Nodes DAG (`geo_nodes.rs`)** | **2.28 ms** | 20.5K-tri fBm + 1,000 Poisson points + realize 12,000 tris |
| **XPBD Cloth + Sphere Collider (`physics.rs`)** | **0.182 ms / frame** | 40×40 (1,681 verts), 4 substeps (~5,500 FPS) |
| **RigidBodyWorld (`physics.rs`)** | **0.014 ms / frame** | 64 dynamic spheres, 4 substeps (~70,000 FPS) |
| **Binary FBX 7.4 Export / Import (`io_scene.rs`)** | **1.43 ms / 5.22 ms** | 20.5K tris + `Skeleton` + zlib arrays (0.49 MB) |
| **XPBD Hair Dynamics (`hair.rs`)** | **0.323 ms / frame** | 500 strands × 8 pts = 4,000 nodes, 4 substeps (~3,100 FPS) |
| **3D Navier-Stokes Smoke Grid (`fluid.rs`)** | **3.24–3.36 ms / frame** | 24×32×24 = 18.4K voxels, zero-alloc vorticity + 10 proj iters (~300 FPS) |
| **3D FLIP/PIC Liquid (`fluid.rs`)** | **0.167–0.203 ms / frame** | 847 particles on 16³ grid (~5,000+ FPS) |

### Frontend Interactive Editing, Booleans, Full 60-Bone Character Frame & Viewport Picking (Release)

| Workload | Measured Release Time | Notes |
| --- | ---: | --- |
| **1M-Vert Edit Gizmo Drag (`EditTransformSession`)** | **0.019–0.035 ms / frame** | 100 selected verts on 1M-vert mesh: zero-drift drag + `O(touched)` normals + 48B GPU pack (**avg 3 dirty ranges!**) |
| **100K-Vert Proportional Edit (`proportional_translate`)** | **5.68 ms** | 1,000 selected verts, `r=0.8`, 16,856 verts moved (16-core flat chained spatial-hash + `O(touched)` normals/undo) |
| **Edit Mode Ops (Extrude / Inset / Bevel 5.2 / LoopCut)** | **1.44–1.89 / 1.08–1.23 / 0.66–0.95 / 0.88–1.28 ms** | Extrude 256f, Inset 256f, Bevel 5.2 (256e, 2 seg), LoopCut (64×64 grid) |
| **Merge by Distance (`100K → 50.2K verts`)** | **70.89 ms** | Flat chained spatial-hash welding 50,244 real vertices + full `HalfEdgeMesh` rebuild |
| **Manifold Booleans (2× 5,120-tri spheres)** | **Union 44.9–76.1 ms / Diff 34.1–43.9 ms** | Exact coplanar tie-breaking + T-junction manifold healing |
| **20-Bone Geodesic Bone Heat (20.5K tris)** | **37.66–39.70 ms** | AVX2 BVH8 line-of-sight visibility + cotangent SSOR-PCG diffusion |
| **Full 60-Bone Animated Character Frame (20.5K tris)** | **0.362–0.872 ms / frame** | End-to-end: `NLA(0.004ms) + Eval(0.008ms) + DQS(0.147ms) + Normals(0.067ms) + GPU48B(0.135ms)` (**1,150–2,760 FPS!**) |
| **Cross-Topology Data Transfer (`20.5K → 20.5K tris`)** | **2.77–3.51 ms** | Spatial-grid nearest-surface barycentric Normals + UV0 + Color + Weights + Mask + FaceSet |
| **Topological Dual Mesh (`20.5K tris`)** | **20.31–20.42 ms** | Full manifold dual polygonization |
| **500-Body `RigidBodyWorld` (4 substeps)** | **0.594–0.679 ms / frame** | Spatial-hash $O(N)$ broadphase + sequential impulses (**~1,500 FPS!**) |
| **Viewport Box Select (`100K verts`, 16 cores)** | **0.208–0.237 ms (X-Ray) / 0.270–0.309 ms (Occluded)** | Exact per-pixel perspective/ortho `RayBvh` occlusion culling |
| **Multi-Object `Scene::raycast_scene` (10× 20.5K = 205K tris)** | **0.71–0.88 µs / ray** | Full 4×4 inverse-transform world-space picking (**1.1M–1.4M rays/sec**) |
| **Zero-Copy `EditOverlayCache::sync` (`100K verts / 200K edges`)** | **1.10–1.41 ms cold / 1.18–1.23 µs cached** | Contiguous wireframe `edge_pairs` + `edge_flags` (`SELECTED \| SEAM \| SHARP \| BOUNDARY`) |
