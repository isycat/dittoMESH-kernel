# dittomesh

Ultra-fast, zero-GC mesh editing and sculpting kernel built in **Rust** (orchestration, scene/undo state, Morton-sorted PBVH, 5-domain columnar attributes, compact half-edge/radial topology) and **Zig** (AVX2/NEON SIMD sculpt deformation, localized normals & 48-byte GPU packing, 8-wide BVH culling, LBS/DQS skinning, Catmull-Clark & n-gon triangulation).

Exposes a **zero-copy C ABI** ([`include/dittomesh.h`](include/dittomesh.h)), native **Rust** crate (`dittomesh-core`), first-class **Kotlin JVM** bindings (Java 21+ FFM `MemorySegment`), and **Kotlin Native** bindings (`cinterop`) for `moonshine`, `dittoCAD`, and standalone Rust/Kotlin frontends.

## Measured Performance (16-thread desktop CPU, release build)

| Mesh Scale | Operation | Measured Time | Throughput / Notes |
| --- | --- | ---: | --- |
| **100K verts / 200K tris** | Sculpt Draw dab (1.1K verts + normals) | **146.7 µs** | **6,815 dabs/sec** |
| **1M verts / 2M tris** | Sculpt Draw dab (11.4K verts + normals) | **262.1 µs** | **3,816 dabs/sec** |
| **4M verts / 8M tris** | Sculpt Draw dab (45.7K verts + normals) | **456.9 µs** | **2,189 dabs/sec** |
| **4M verts / 8M tris** | Sculpt Smooth dab (78K verts) | **1.55 ms** | Zero full-mesh 1-ring rebuild |
| **4M verts / 8M tris** | Sculpt Inflate + X Symmetry (564K verts) | **5.61 ms** | **100+ M deformed verts/sec** |
| **4M verts / 8M tris** | Exact BVH Raycast (Zig Möller–Trumbore) | **11.33 µs/ray** | **88K rays/sec** (1.26× from 100K → 4M!) |
| **4M verts / 8M tris** | Dirty-range 48B `moonshine` GPU pack | **1.01 ms** | 26× less work than full upload |
| **4M verts / 8M tris** | Sculpt Undo / Redo (`O(touched)`) | **2.05 ms / 1.97 ms** | Zero full-mesh copy |
| **100K verts** | LBS / DQS Skinning (Zig) | **0.70 ms / 1.77 ms** | **143.7M / 56.7M verts/sec** |
| **Cube → 7 levels** | Catmull-Clark Subdivision (196K tris) | **27.3 ms** | Zig stencil + boundary/crease rules |

See [`docs/benchmarks.md`](docs/benchmarks.md) for the full breakdown.

## Architecture Highlights

- **Zero third-party dependencies** in `dittomesh-core` and `dittomesh-ffi`: sub-5s release builds, zero bloat, deterministic compilation.
- **Morton-Sorted SoA PBVH:** O(N) 3-pass radix sort on 30-bit Morton codes makes every 512-vertex PBVH leaf 100% contiguous in SoA `(px, py, pz)` memory → AVX2 streaming at DRAM speed, lock-free parallel dispatch across cores via a persistent worker pool, and direct `O(dirty)` GPU upload ranges.
- **Compact `u32` Half-Edge + Cyclic Radial-Edge Topology:** Full arbitrary n-gon and non-manifold support without 64-bit pointer chasing or per-element heap allocations (`Edit`: Catmull-Clark subdivide, region extrude, face inset, edge bevel, quad loop cut, delete, O(N) spatial-hash merge, transforms, edge-loop & linked selection).
- **Future-Ready 5-Domain Attribute Store:** Typed contiguous columns across `Vertex`, `Edge`, `Face`, `Corner`, and `Mesh` domains — architected from day one for:
  - **UV Tools:** Multi-layer `Corner`/`Vertex` UV sets (`uv0`, `uv1`, `uv2`), edge seam bitsets, UV island IDs, pinned UV bitsets.
  - **3D Painting:** Multi-channel PBR layers (RGBA color, roughness, metallic, height, masks) + dirty-range streaming.
  - **Rigging & Weight Painting:** 4-influence dense SIMD weights (`SKIN_INDICES4`, `SKIN_WEIGHTS4`), named bone groups, LBS & DQS Zig kernels.
  - **Hybrid CAD Integration (`dittoCAD`):** Zero-copy provenance columns (`CAD_BODY_ID`, `CAD_FACE_ID`) linking tessellated B-Rep faces back to `dittoCAD` without duplicating CAD kernel code.
- **Direct `moonshine` Render Interop:** Incremental Zig packing into `moonshine.render.MeshData`'s exact 48-byte GPU vertex format (3×f32 pos, 2×snorm16 octahedral normal, 4×snorm8 tangent, 4×unorm8 RGBA, 3×float2 UV) exposed directly via `MemorySegment`.

## Building & Running

Prerequisites: Rust (`1.99+`) and Zig (`0.16+` on `PATH`, via `ZIG=/path/to/zig`, or in the Moonshine/Gradle cache).

```bash
# Run all Rust + Zig + FFI unit tests
cargo test --workspace

# Build release shared library (dittomesh.dll / libdittomesh.so / libdittomesh.dylib) & benchmark binary
cargo build --release --workspace

# Run performance benchmarks (100K, 1M, 4M verts, subdivision, skinning)
cargo run --release -p dittomesh-bench
```

See [`docs/architecture.md`](docs/architecture.md) and [`docs/ffi-and-bindings.md`](docs/ffi-and-bindings.md) for deep dives.
