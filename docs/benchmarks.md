# dittomesh Benchmarks (Head-to-Head vs. Blender 4.3.2)

Measured on the same 16-thread x86_64 Windows desktop CPU (`dittomesh-bench --release` with Rust `1.99.1` thin-LTO `opt-level=3`, Zig `0.16.0` `-OReleaseFast -mcpu=x86_64_v3` vs. Blender `4.3.2 --background --factory-startup`).

Reproduce `dittomesh` numbers with:

```bash
cargo run --release -p dittomesh-bench
```

## Head-to-Head vs. Blender 4.3.2

| Benchmark | Blender 4.3.2 | `dittomesh` | Speedup |
| --- | ---: | ---: | ---: |
| 1M-vert Grid Generation | 753.1 ms | **14.99 ms** | **50.2× faster** |
| 4M-vert Grid Generation | 3,155.0 ms | **68.19 ms** | **46.3× faster** |
| BVH Build (1M verts / 2M tris) | 329.6 ms | **18.89 ms** | **17.4× faster** |
| QEM Decimate (20,480 → 5,120 tris, 75%) | 36.96 ms | **2.27 ms** | **16.3× faster** |
| BVH Build (4M verts / 8M tris) | 1,162.1 ms | **76.01 ms** | **15.3× faster** |
| Voxel Remesh (5,120 tris, v=0.05 → ~7.6K quads) | 55.76 ms | **3.74 ms** | **14.9× faster** |
| Raycast (1M verts / 2M tris) | 6.26 µs/ray | **0.399–0.474 µs/ray** | **13.2–15.7× faster** |
| Catmull-Clark Level 6 (24.5K quads) | 12.28 ms | **0.89–1.03 ms** | **11.9–13.8× faster** |
| 1M-vert Edit Mode Topology Build | 619.7 ms | **48.73–52.35 ms** | **11.8–12.7× faster** |
| Catmull-Clark Level 7 (98.3K quads) | 22.04 ms | **2.33–2.52 ms** | **8.7–9.5× faster** |
| Raycast (4M verts / 8M tris) | 5.82 µs/ray | **0.627–0.743 µs/ray** | **7.8–9.3× faster** |
| Raycast (100K verts / 200K tris) | 1.46 µs/ray | **0.169–0.192 µs/ray** | **7.6–8.6× faster** |

## Sculpting, Dirty-Range Streaming & Skinning Breakdown

| Metric | 100K Verts / 200K Tris | 1M Verts / 2M Tris | 4M Verts / 8M Tris |
| --- | ---: | ---: | ---: |
| Morton PBVH build + `vert_tris` CSR | 5.04 ms | 34.20 ms | 144.52 ms |
| Quantized AVX2 BVH8 + `TriPacket8` build | 3.74 ms | 18.89 ms | 76.01 ms |
| Quantized AVX2 BVH8 Raycast (1,000 rays) | **0.169–0.192 µs/ray** | **0.399–0.474 µs/ray** | **0.627–0.743 µs/ray** |
| Sculpt Draw dab (radius 0.6 + exact normals) | **124.0 µs** (8,066/s) | **275.7 µs** (3,627/s) | **511–560 µs** (1,785–1,955/s) |
| Dirty-range 48B `moonshine` GPU pack | **43.7 µs** | **314.4 µs** | **817–893 µs** |
| Sculpt Undo / Redo (`O(touched)`) | **125.4 / 133.1 µs** | **580.7 / 684.5 µs** | **1.86–2.52 ms** |
| Sculpt Inflate + X-Symmetry (radius 1.5) | **409.2 µs** | **1.63 ms** | **5.29–5.96 ms** |
| Sculpt Smooth (CSR Zig) | **222.1 µs** | **429.3 µs** | **1.29 ms** |

- **Parallel Zig LBS Skinning (100,489 verts):** **147–150 µs/frame (669–683 M-verts/sec)**
- **Parallel Zig DQS Skinning (100,489 verts):** **227 µs/frame (443 M-verts/sec)**
