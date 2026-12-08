# dittomesh Benchmarks (Head-to-Head vs. Blender 5.3.0)

Measured on the same 16-thread x86_64 Windows desktop CPU (`dittomesh-bench --release` with Rust `1.99.1` thin-LTO `opt-level=3`, Zig `0.16.0` `-OReleaseFast -mcpu=x86_64_v3` vs. **Blender 5.3.0** release `02f0899d78e3 --background --factory-startup`).

Reproduce `dittomesh` numbers with:

```bash
cargo run --release -p dittomesh-bench
```

## Head-to-Head vs. Blender 5.3.0

| Benchmark | Blender 5.3.0 | `dittomesh` | Speedup vs. Blender 5.3.0 |
| --- | ---: | ---: | ---: |
| Dirty Vertex Colors Cavity/AO (100K mesh, 2 blur) | 3,338.94 ms | **3.90–5.24 ms** | **637–856× faster** |
| Weight Normalize All (100K mesh) | 7.30 ms | **0.08–0.18 ms** | **40.6–91.3× faster** |
| Weight Quantize (100K mesh, 4 steps) | 15.38 ms | **0.17 ms** | **90.5× faster** |
| Weight Levels (100K mesh) | 11.85 ms | **0.14 ms** | **84.6× faster** |
| SLIM Minimum-Stretch Unwrap (20,480 tris, 10 iters) | 855.55 ms | **8.40–15.40 ms** | **55.6–101.9× faster** |
| Armature LBS Skinning (100K verts) | 6.553 ms/frame | **0.142–0.179 ms/frame** | **36.6–46.1× faster** |
| 4M-vert Grid Generation | 2,625.32 ms | **69.87–79.98 ms** | **32.8–37.6× faster** |
| 1M-vert Grid Generation | 621.35 ms | **15.92–18.23 ms** | **34.1–39.0× faster** |
| SLIM Minimum-Stretch Unwrap (5,120 tris, 10 iters) | 131.15 ms | **2.47–4.16 ms** | **31.5–53.1× faster** |
| Weight Smooth (100K mesh, 3 iters) | 19.75 ms | **0.69 ms** | **28.6× faster** |
| 100K-vert Grid Generation | 49.97 ms | **1.83–2.32 ms** | **21.5–27.3× faster** |
| QEM Decimate (20,480 → 5,120 tris, 75%) | 53.19 ms | **2.40–3.05 ms** | **17.4–22.2× faster** |
| Armature DQS Skinning (100K verts) | 3.919 ms/frame | **0.231–0.292 ms/frame** | **13.4–17.0× faster** |
| BVH Build (4M verts / 8M tris) | 846.39 ms | **54.78–66.95 ms** | **12.6–15.5× faster** |
| BVH Build (1M verts / 2M tris) | 162.73 ms | **13.19–15.18 ms** | **10.7–12.3× faster** |
| 1M-vert Edit Mode Topology Build | 476.06 ms | **43.43–45.36 ms** | **10.5–11.0× faster** |
| Catmull-Clark Level 7 (98.3K quads) | 11.20 ms | **0.99–1.61 ms** | **7.0–11.3× faster** |
| Catmull-Clark Level 6 (24.5K quads) | 4.15 ms | **0.38–0.75 ms** | **5.5–10.9× faster** |
| Voxel Remesh (5,120 tris, v=0.05 → ~7.6K quads) | 31.75 ms | **2.76–3.99 ms** | **8.0–11.5× faster** |
| Smart UV Project (5,120 / 20,480 tris, Corner UVs) | 2.57 / 9.43 ms | **0.45 / 1.44 ms** | **5.7× / 6.5× faster** |
| Raycast (100K / 1M / 4M verts) | 1.37 / 2.78 / 4.03 µs | **0.15 / 0.46 / 0.67 µs** | **6.0–9.0× faster** |

## Layered PBR, Substance Graph, Mesh Map Baking & Interactive Painting Breakdown

- **AVX2 BVH8 Mesh Map Baker (`512×512`, all 7 maps w/ 8-ray AO + 4px dilation):** **36.78 ms**
- **Multi-Layer PBR + Substance Designer Graph Full Eval (`512×512`, 3 layers + Smart Mask + RNM):** **48.46 ms**
- **Interactive 3D Multi-Channel Paint Dab + Dirty-Rect Composite (`512×512`):** **18.84 ms**
- **Vertex Paint (50 PBVH dabs w/ X-Symmetry, 100K mesh):** **4.58 ms** (**92 µs/dab**, 10,800+ dabs/sec)
- **3D-to-2D UDIM Texture Projection Paint (20 dabs on `1024×1024`):** **3.95 ms** (**198 µs/dab**, 5,050 dabs/sec)
- **Morphological UV Seam Bleed Dilation (`1024×1024`, 4px margin):** **2.15 ms** (frontier-queue parallel)
- **Weight Paint (50 PBVH dabs w/ Auto-Normalize + X-Mirror, 100K mesh):** **17.12 ms** (**342 µs/dab**)
- **Headless Studio Showcase (`dittomesh-demo`):** Full Watertight Remesh → Sculpt Layer → 2-Island Single-Seam Tutte+SLIM UV → 7-Map AVX2 Baker → 4-Layer Substance Designer/Painter PBR → 2-Bone IK + DQS → 1024×1024 2×2 MSAA + 8-ray AO PBR Raytrace (~37M rays) + PNG/GLB export in **531.83 ms total**.

## Sculpting, Dirty-Range Streaming & Skinning Breakdown

| Metric | 100K Verts / 200K Tris | 1M Verts / 2M Tris | 4M Verts / 8M Tris |
| --- | ---: | ---: | ---: |
| Morton PBVH build + `vert_tris` CSR | 5.22 ms | 36.52–39.34 ms | 154.09–158.99 ms |
| Quantized AVX2 BVH8 + `TriPacket8` build | 2.13–2.14 ms | **13.73–14.81 ms** | **54.78–59.71 ms** |
| Quantized AVX2 BVH8 Raycast (1,000 rays) | **0.153–0.175 µs/ray** | **0.510–0.513 µs/ray** | **0.694–0.777 µs/ray** |
| Sculpt Draw dab (radius 0.6 + exact normals) | **155–162 µs** (6,171–6,442/s) | **327–342 µs** (2,923–3,055/s) | **542–612 µs** (1,634–1,847/s) |
| Dirty-range 48B `moonshine` GPU pack | **45.1–47.0 µs** | **422–644 µs** | **698–953 µs** |
| Sculpt Undo / Redo (`O(touched)`) | **119–159 µs** | **529–669 µs** | **1.48–2.01 ms** |
| Sculpt Inflate + X-Symmetry (radius 1.5) | **495–571 µs** | **1.76–1.94 ms** | **5.59–6.16 ms** |
| Sculpt Smooth (CSR Zig) | **234–272 µs** | **379–581 µs** | **1.38–1.40 ms** |

- **Parallel Zig LBS Skinning (100,489 verts):** **136.5–141.6 µs/frame (710–736 M-verts/sec)**
- **Parallel Zig DQS Skinning (100,489 verts):** **226.7–234.0 µs/frame (429–443 M-verts/sec)**
