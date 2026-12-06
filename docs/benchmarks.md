# dittomesh Benchmarks

Measured on a 16-thread x86_64 Windows desktop CPU (`dittomesh-bench --release`, Rust `1.99.1` thin-LTO `opt-level=3`, Zig `0.16.0` `-OReleaseFast -mcpu=x86_64_v3`).

Reproduce with:

```bash
cargo run --release -p dittomesh-bench
```

## Sculpting & Spatial Scaling (100K → 1M → 4M Vertices)

| Metric | 100K Verts / 200K Tris | 1M Verts / 2M Tris | 4M Verts / 8M Tris |
| --- | ---: | ---: | ---: |
| Mesh generation | 1.79 ms | 18.74 ms | 62.95 ms |
| Parallel Morton PBVH build + `vert_tris` CSR | 4.60 ms (197 leaves) | 38.89 ms (1,958 leaves) | 162.94 ms (7,821 leaves) |
| Parallel initial full 48B `moonshine` vertex pack | 0.53 ms | 4.88 ms | 21.17 ms |
| Exact BVH + Zig Möller–Trumbore raycast | **8.63 µs/ray** | **9.40 µs/ray** | **11.25 µs/ray** |
| Sculpt Draw dab (radius 0.6 + exact normals) | **135.5 µs** (7,381/s) | **231.8 µs** (4,315/s) | **468.2 µs** (2,136/s) |
| Dirty-range 48B `moonshine` vertex pack | **46.7 µs** (12.8K verts) | **343.2 µs** (71.2K verts) | **699.7 µs** (259.6K verts) |
| Sculpt Undo / Redo (`O(touched)`) | **155.9 / 120.2 µs** | **573.9 / 422.7 µs** | **1.76 / 1.63 ms** |
| Sculpt Inflate + X-Symmetry (radius 1.5) | **547.2 µs** (14.1K verts) | **1.49 ms** (141K verts) | **5.96 ms** (564K verts) |
| Sculpt Smooth (Laplacian over CSR) | **213.4 µs** (1.95K verts) | **393.5 µs** (19.5K verts) | **1.31 ms** (78K verts) |

## Mesh Editing, Remeshing, Decimation & Skinning

| Benchmark | Result |
| --- | --- |
| Catmull-Clark Subdivision: Cube → 6 levels (24,576 quads / 49,152 tris) | **6.86 ms** |
| Catmull-Clark Subdivision: Cube → 7 levels (98,304 quads / 196,608 tris) | **28.54 ms** |
| Parallel Surface Nets All-Quad Voxel Remesh (v=0.05, 5K-tri → 7,584 quads / 15,168 tris) | **6.20 ms** |
| Garland–Heckbert QEM Decimation (20,480 → 5,120 tris, 75% reduction) | **11.26 ms** |
| Parallel Zig LBS Skinning (100,489 verts) | **140.1 µs/frame (717.1 M-verts/sec)** |
| Parallel Zig DQS Skinning (100,489 verts) | **217.4 µs/frame (462.1 M-verts/sec)** |
