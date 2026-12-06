# dittomesh

Ultra-fast, zero-GC mesh editing and sculpting kernel built in **Rust** (orchestration, scene/undo state, Morton-sorted PBVH, persistent worker pool, 5-domain columnar attributes, compact half-edge/radial topology, multiresolution, Surface Nets remeshing, Dyntopo, QEM decimation) and **Zig** (AVX2/NEON SIMD sculpt deformation, Kelvinlet elastic deform, localized normals & 48-byte GPU packing, 8-wide BVH culling, LBS/DQS skinning, Catmull-Clark & n-gon triangulation).

Exposes a **zero-copy C ABI** ([`include/dittomesh.h`](include/dittomesh.h)), native **Rust** crate (`dittomesh-core`), first-class **Kotlin JVM** bindings (Java 21+ FFM `MemorySegment`), and **Kotlin Native** bindings (`cinterop`) for `moonshine`, `dittoCAD`, and standalone Rust/Kotlin frontends.

## Measured Performance (16-thread desktop CPU, release build)

| Mesh Scale | Operation | Measured Time | Throughput / Notes |
| --- | --- | ---: | --- |
| **100K verts / 200K tris** | Sculpt Draw dab (1.1K verts + normals) | **135.5 µs** | **7,381 dabs/sec** |
| **1M verts / 2M tris** | Sculpt Draw dab (11.4K verts + normals) | **231.8 µs** | **4,315 dabs/sec** |
| **4M verts / 8M tris** | Sculpt Draw dab (45.7K verts + normals) | **468.2 µs** | **2,136 dabs/sec** |
| **4M verts / 8M tris** | Sculpt Smooth dab (78K verts) | **1.31 ms** | Direct over `vert_tris` CSR |
| **4M verts / 8M tris** | Exact BVH Raycast (Zig Möller–Trumbore) | **11.25 µs/ray** | **88K rays/sec** (1.3× across 40× scale) |
| **4M verts / 8M tris** | Dirty-range 48B `moonshine` GPU pack | **0.70 ms** | 30× less work than full upload |
| **4M verts / 8M tris** | Sculpt Undo / Redo (`O(touched)`) | **1.76 ms / 1.63 ms** | Zero full-mesh copy |
| **100K verts** | Zig LBS / DQS Skinning (parallel) | **140 µs / 217 µs** | **717M / 462M verts/sec** |
| **Cube → 7 levels** | Catmull-Clark Subdivision (196K tris) | **28.5 ms** | Zig stencil + boundary/crease rules |
| **5K-tri → 15K-tri** | Surface Nets All-Quad Voxel Remesh | **6.20 ms** | Parallel SDF + Taubin smooth |
| **20.5K → 5.1K tris** | Garland–Heckbert QEM Decimation (75%) | **11.26 ms** | Boundary & normal-flip guarded |

See [`docs/benchmarks.md`](docs/benchmarks.md) for the full breakdown.

## Feature Coverage

### Sculpting
- **18 Brushes:** Draw, Clay, Clay Strips, Inflate, Smooth, Grab, Pinch, Crease, Flatten, Scrape, Fill, Mask, Weight Paint, **Kelvinlet Elastic Deform**, **Snake Hook**, **Twist / Rotate**, **Slide Relax** (tangent-plane topology relaxation), and **Face Sets**.
- **Symmetry & Stencils:** Mirror X/Y/Z combined with N-fold **Radial Symmetry** around X/Y/Z, 6 SIMD falloff curves, and 2D tangent-space **Alpha Stencil** textures.
- **Mask Toolkit:** Clear, Fill, Invert, Smooth, Grow, Shrink.
- **Topology-Changing Sculpting:** Parallel all-quad **Surface Nets Voxel Remesh**, **Dyntopo** local adaptive edge split/collapse inside brush sphere, and hierarchical **Multiresolution** Catmull-Clark displacement levels (`add_level` / `switch_level`).

### Mesh Editing
- **Compact `u32` Half-Edge + Cyclic Radial-Edge Topology:** Full arbitrary n-gon & non-manifold support with zero 64-bit pointer chasing.
- **Modeling Operators:** Catmull-Clark Subdivision (with edge creases), Region Extrude, Face Inset, Edge Bevel, Quad Loop Cut, **Plane Bisect / Knife Slice** (with cap fill), **Solidify / Shell**, **Mirror + Bisect + Weld**, **Bridge Edge Loops** (minimum-twist alignment + segments), **Tris-to-Quads**, **Poke Faces**, Delete, O(N) Spatial-Hash Merge by Distance, **QEM Decimation**, Flip & **Recalculate Normals Outside** (signed volume shell orientation), Mark Sharp by Angle.
- **Transforms & Soft Selection:** SIMD 4×4 transforms and **Proportional Editing** (Euclidean & Geodesic/Connected Dijkstra falloff).
- **Selections:** Hardware-CTZ `BitSet`, Edge Loop, Connected/Linked Island, Select More / Less, Boundary Edges, Non-Manifold Edges, **Dijkstra Geodesic Shortest Path**, and Linked-Flat Coplanar Face selection.

### Future-Ready Ecosystem Core
- **UV Tools:** Multi-layer `Corner`/`Vertex` UV sets (`uv0`–`uv2`), `edge_seam` & `uv_pinned` bitsets, `uv_island` IDs.
- **3D Painting:** Multi-channel PBR layers (RGBA color, roughness, metallic, height, masks) + dirty-range GPU streaming.
- **Rigging & Skinning:** 4-influence dense SIMD weights, named bone groups, parallel Zig LBS & DQS kernels.
- **Hybrid CAD (`dittoCAD`):** Zero-copy provenance columns (`CAD_BODY_ID`, `CAD_FACE_ID`) linking tessellated B-Rep bodies directly back to `dittoCAD` without duplicating CAD kernel code.
- **Zero-Copy `moonshine` Render Interop:** Incremental Zig packing into `moonshine.render.MeshData`'s exact 48-byte GPU vertex format exposed via `MemorySegment`.

## Building & Running

```bash
# Run all Rust + Zig + FFI unit tests
cargo test --workspace

# Build release shared library (dittomesh.dll / libdittomesh.so / libdittomesh.dylib) & benchmark binary
cargo build --release --workspace

# Run performance benchmarks (100K, 1M, 4M verts, subdivision, skinning, remesh, decimation)
cargo run --release -p dittomesh-bench
```
