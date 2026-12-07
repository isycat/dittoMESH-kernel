# dittomesh Benchmarks (Head-to-Head vs. Blender 5.3.0)

Measured on the same 16-thread x86_64 Windows desktop CPU (`dittomesh-bench --release` with Rust `1.99.1` thin-LTO `opt-level=3`, Zig `0.16.0` `-OReleaseFast -mcpu=x86_64_v3` vs. **Blender 5.3.0** release `02f0899d78e3 --background --factory-startup`).

Reproduce `dittomesh` numbers with:

```bash
cargo run --release -p dittomesh-bench
```

## Head-to-Head vs. Blender 5.3.0

| Benchmark | Blender 5.3.0 | `dittomesh` | Speedup vs. Blender 5.3.0 |
| --- | ---: | ---: | ---: |
| Dirty Vertex Colors Cavity/AO (100K mesh, 2 blur) | 3,338.94 ms | **3.90 ms** | **856.1× faster** |
| SLIM Minimum-Stretch Unwrap (20,480 tris, 10 iters) | 855.55 ms | **8.40 ms** | **101.9× faster** |
| SLIM Minimum-Stretch Unwrap (5,120 tris, 10 iters) | 131.15 ms | **2.47 ms** | **53.1× faster** |
| Weight Normalize All (100K mesh) | 7.30 ms | **0.18 ms** | **40.6× faster** |
| 4M-vert Grid Generation | 2,625.32 ms | **69.87–76.71 ms** | **34.2–37.6× faster** |
| 1M-vert Grid Generation | 621.35 ms | **16.09–18.23 ms** | **34.1–38.6× faster** |
| 100K-vert Grid Generation | 49.97 ms | **1.83–1.90 ms** | **26.3–27.3× faster** |
| QEM Decimate (20,480 → 5,120 tris, 75%) | 53.19 ms | **2.40–2.85 ms** | **18.7–22.2× faster** |
| BVH Build (4M verts / 8M tris) | 846.39 ms | **54.78–59.71 ms** | **14.2–15.5× faster** |
| BVH Build (1M verts / 2M tris) | 162.73 ms | **13.19–14.81 ms** | **11.0–12.3× faster** |
| Voxel Remesh (5,120 tris, v=0.05 → ~7.6K quads) | 31.75 ms | **2.76–3.55 ms** | **8.9–11.5× faster** |
| Catmull-Clark Level 7 (98.3K quads) | 11.20 ms | **0.99–1.23 ms** | **9.1–11.3× faster** |
| Catmull-Clark Level 6 (24.5K quads) | 4.15 ms | **0.38–0.45 ms** | **9.2–10.9× faster** |
| 1M-vert Edit Mode Topology Build | 476.06 ms | **43.49–45.36 ms** | **10.5–10.9× faster** |
| Raycast (100K verts / 200K tris) | 1.37 µs/ray | **0.153–0.188 µs/ray** | **7.3–9.0× faster** |
| Weight Smooth (100K mesh, 3 iters) | 19.75 ms | **2.69–3.15 ms** | **6.3–7.3× faster** |
| Raycast (1M verts / 2M tris) | 2.78 µs/ray | **0.464–0.513 µs/ray** | **5.4–6.0× faster** |
| Raycast (4M verts / 8M tris) | 4.03 µs/ray | **0.670–0.777 µs/ray** | **5.2–6.0× faster** |
| Smart UV Project (5,120 / 20,480 tris) | 2.57 / 9.43 ms | **0.49 / 2.69 ms** | **5.2× / 3.5× faster** |

## UV, Vertex Paint, 3D UDIM Texture Paint & Weight Paint Breakdown

- **Vertex Paint (50 PBVH dabs w/ X-Symmetry, 100K mesh):** **4.75 ms** (**95 µs/dab**, 10,500+ dabs/sec)
- **3D-to-2D UDIM Texture Projection Paint (20 dabs on `1024×1024`, 265K texels):** **3.51 ms** (**176 µs/dab**, 5,698 dabs/sec)
- **Morphological UV Seam Bleed Dilation (`1024×1024`, 4px margin):** **1.92 ms** (frontier-queue parallel)
- **Weight Paint (50 PBVH dabs w/ Auto-Normalize + X-Mirror, 100K mesh):** **14.25 ms** (**285 µs/dab**, 3,500 dabs/sec)
- **Headless Showcase (`dittomesh-demo`):** Full Sculpt → Remesh → SLIM UV → 3D UDIM Paint → Weight Paint + DQS → 1024×1024 2×2 MSAA + 8-ray AO AVX2 Raytrace (~37M rays) + PNG/GLB export in **306.57 ms total**.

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
