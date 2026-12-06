# dittomesh Benchmarks

Measured on a 16-thread x86_64 Windows desktop CPU (`dittomesh-bench --release`, Rust `1.99.1` thin-LTO `opt-level=3`, Zig `0.16.0` `-OReleaseFast -mcpu=x86_64_v3`).

Reproduce with:

```bash
cargo run --release -p dittomesh-bench
```

## Sculpting & Spatial Scaling (100K → 1M → 4M Vertices)

| Metric | 100K Verts / 200K Tris | 1M Verts / 2M Tris | 4M Verts / 8M Tris |
| --- | ---: | ---: | ---: |
| Mesh generation | 1.69 ms | 15.95 ms | 62.95 ms |
| Morton PBVH build + `vert_tris` CSR | 4.70 ms (197 leaves) | 53.01 ms (1,958 leaves) | 223.58 ms (7,821 leaves) |
| Initial full 48B `moonshine` vertex pack | 0.75 ms | 7.13 ms | 25.97 ms |
| Exact BVH + Zig Möller–Trumbore raycast | **8.95 µs/ray** | **9.69 µs/ray** | **11.33 µs/ray** |
| Sculpt Draw dab (radius 0.6 + exact normals) | **146.7 µs** (6,815/s) | **262.1 µs** (3,816/s) | **456.9 µs** (2,189/s) |
| Dirty-range 48B `moonshine` vertex pack | **51.1 µs** (12.8K verts) | **238.0 µs** (71.2K verts) | **1.01 ms** (259.6K verts) |
| Sculpt Undo / Redo (`O(touched)`) | **158.6 / 100.1 µs** | **537.4 / 518.2 µs** | **2.05 / 1.97 ms** |
| Sculpt Inflate + X-Symmetry (radius 1.5) | **524.4 µs** (14.1K verts) | **1.46 ms** (141K verts) | **5.61 ms** (564K verts) |
| Sculpt Smooth (Laplacian over CSR) | **202.2 µs** (1.95K verts) | **476.2 µs** (19.5K verts) | **1.55 ms** (78K verts) |

## Mesh Editing & Skinning

| Benchmark | Result |
| --- | --- |
| Catmull-Clark Subdivision: Cube → 6 levels (24,576 quads / 49,152 tris) | **6.32 ms** |
| Catmull-Clark Subdivision: Cube → 7 levels (98,304 quads / 196,608 tris) | **27.34 ms** |
| Zig LBS Skinning (100,489 verts) | **699.3 µs/frame (143.7 M-verts/sec)** |
| Zig DQS Skinning (100,489 verts) | **1,773.1 µs/frame (56.7 M-verts/sec)** |
