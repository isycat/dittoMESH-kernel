# dittomesh Benchmarks (Head-to-Head vs. Blender 5.3.0)

Measured on the same 16-thread x86_64 Windows desktop CPU (`dittomesh-bench --release` with Rust `1.99.1` thin-LTO `opt-level=3`, Zig `0.16.0` `-OReleaseFast -mcpu=x86_64_v3` vs. **Blender 5.3.0** release `02f0899d78e3 --background --factory-startup`).

Reproduce `dittomesh` numbers with:

```bash
cargo run --release -p dittomesh-bench
```

## Head-to-Head vs. Blender 5.3.0

| Benchmark | Blender 5.3.0 | `dittomesh` | Speedup vs. Blender 5.3.0 |
| --- | ---: | ---: | ---: |
| 1M-vert Grid Generation | 621.35 ms | **14.99–19.74 ms** | **31.5–41.5× faster** |
| 4M-vert Grid Generation | 2,625.32 ms | **68.19–81.20 ms** | **32.3–38.5× faster** |
| 100K-vert Grid Generation | 49.97 ms | **1.80 ms** | **27.8× faster** |
| QEM Decimate (20,480 → 5,120 tris, 75%) | 53.19 ms | **2.27–2.77 ms** | **19.2–23.4× faster** |
| BVH Build (4M verts / 8M tris) | 846.39 ms | **76.01–119.16 ms** | **7.1–11.1× faster** |
| 1M-vert Edit Mode Topology Build | 476.06 ms | **48.73–57.77 ms** | **8.2–9.8× faster** |
| BVH Build (1M verts / 2M tris) | 162.73 ms | **18.48–26.85 ms** | **6.1–8.8× faster** |
| Voxel Remesh (5,120 tris, v=0.05 → ~7.8K quads) | 31.75 ms | **3.74–4.44 ms** | **7.2–8.5× faster** |
| Raycast (100K verts / 200K tris) | 1.37 µs/ray | **0.164–0.192 µs/ray** | **7.1–8.4× faster** |
| Raycast (1M verts / 2M tris) | 2.78 µs/ray | **0.376–0.474 µs/ray** | **5.9–7.4× faster** |
| Raycast (4M verts / 8M tris) | 4.03 µs/ray | **0.627–0.973 µs/ray** | **4.1–6.4× faster** |
| Catmull-Clark Level 7 (98.3K quads) | 11.20 ms | **2.33–2.81 ms** | **4.0–4.8× faster** |
| Catmull-Clark Level 6 (24.5K quads) | 4.15 ms | **0.89–1.17 ms** | **3.5–4.7× faster** |

## Sculpting, Dirty-Range Streaming & Skinning Breakdown

| Metric | 100K Verts / 200K Tris | 1M Verts / 2M Tris | 4M Verts / 8M Tris |
| --- | ---: | ---: | ---: |
| Morton PBVH build + `vert_tris` CSR | 5.01 ms | 34.20–38.42 ms | 144.52–166.35 ms |
| Quantized AVX2 BVH8 + `TriPacket8` build | 3.37–3.74 ms | 18.48–26.85 ms | 76.01–119.16 ms |
| Quantized AVX2 BVH8 Raycast (1,000 rays) | **0.164–0.192 µs/ray** | **0.376–0.474 µs/ray** | **0.627–0.973 µs/ray** |
| Sculpt Draw dab (radius 0.6 + exact normals) | **124–129 µs** (7,778–8,066/s) | **276–310 µs** (3,222–3,627/s) | **511–560 µs** (1,785–1,955/s) |
| Dirty-range 48B `moonshine` GPU pack | **43.5 µs** | **314–362 µs** | **661–893 µs** |
| Sculpt Undo / Redo (`O(touched)`) | **125–157 µs** | **581–685 µs** | **1.76–2.52 ms** |
| Sculpt Inflate + X-Symmetry (radius 1.5) | **409–485 µs** | **1.63–1.83 ms** | **5.29–5.96 ms** |
| Sculpt Smooth (CSR Zig) | **168–222 µs** | **429–487 µs** | **1.29–1.59 ms** |

- **Parallel Zig LBS Skinning (100,489 verts):** **147–150 µs/frame (669–683 M-verts/sec)**
- **Parallel Zig DQS Skinning (100,489 verts):** **227–233 µs/frame (432–443 M-verts/sec)**
