# dittomesh Architecture

## 1. Core Design Philosophy

`dittomesh` is architected to beat Blender (BMesh + Sculpt PBVH + CustomData) and Maya (Dependency Graph + PolyMesh) by orders of magnitude across sculpting, polygon editing, spatial queries, undo/redo, and GPU streaming:

1. **Zero Pointer Chasing:** Every topological reference is a 32-bit index (`u32`, `NONE = 0xFFFF_FFFF`) into flat contiguous arrays — never 64-bit pointers or per-element heap allocations.
2. **SoA Geometry + Spatial Locality:** Vertex coordinates `(px, py, pz)` and normals `(nx, ny, nz)` live in separate contiguous float arrays. Entering Sculpt Mode sorts vertices along a 30-bit Morton Z-curve via an O(N) 3-pass 10-bit radix sort so every 512-vertex PBVH leaf occupies a contiguous slice `[vert_start .. vert_start + vert_count)`.
3. **Dual-Mode Zero-Conversion Pipeline:** High-poly sculpting, painting, skinning, and CAD tessellation run directly on the dense SoA representation (`topo = None`), lazily promoting to `HalfEdgeMesh` only when topological Edit Mode is entered — eliminating Blender's costly full-mesh conversion stalls on mode switches.
4. **Rust Orchestration + Zig SIMD Kernels:**
   - **Rust (`crates/dittomesh-core`):** Ownership, scene graph, persistent lock-free worker pool, 5-domain columnar attributes, dirty-range coalescing, delta-compressed undo/redo, high-level edit operators, and OBJ/PLY I/O.
   - **Zig (`zig/`):** Explicit 8-wide `@Vector(8, f32)` SIMD kernels compiled with `-OReleaseFast -mcpu=x86_64_v3` (AVX2 + FMA + BMI2; auto-legalized to NEON on ARM64 / Wasm SIMD on wasm32):
     - `zig/simd_sculpt.zig`: Draw, Inflate, Clay/Flatten/Scrape/Fill, Grab, Pinch/Crease, Smooth (direct over `vert_tris` CSR), Mask/Weight Paint, and fused single-pass AABB updates.
     - `zig/simd_normals.zig`: Area-weighted triangle normals, localized CSR vertex normals, 8-wide SIMD normalization, and `moonshine` 48-byte octahedral vertex packing.
     - `zig/simd_bvh.zig`: 8-wide SIMD sphere-AABB and ray-AABB slab culling + Möller–Trumbore ray-triangle intersection.
     - `zig/simd_skinning.zig`: Linear Blend Skinning (LBS) and hemisphere-aligned Dual-Quaternion Skinning (DQS).
     - `zig/topo_ops.zig`: Batch n-gon Newell normals/centroids, zero-alloc ear-clipping triangulation, and Catmull-Clark subdivision stencil evaluation.

## 2. Complexity Guarantees

| Subsystem | Complexity | Technique |
| --- | --- | --- |
| Morton PBVH build | `O(N + T)` | 3-pass 10-bit radix sort + counting sort triangle binning |
| Brush sphere cull | `O(log L + k)` | Binary BVH over 8-leaf SIMD clusters (`BvhNode` = 32B) |
| Sculpt dab deformation | `O(touched)` | Persistent worker pool over disjoint leaf slices + Zig AVX2 |
| Localized normal recompute | `O(touched)` | Parallel Zig CSR `vert_tris` gather + SIMD normalize |
| Sculpt Undo / Redo | `O(touched)` | Pre-stroke per-leaf delta swap (zero full-mesh copy) |
| GPU render sync | `O(dirty)` | Coalesced `DirtyRange` partial packing into 48B buffer |
| Raycasting | `O(log L + k_tri)` | Front-to-back BVH traversal + 8-wide SIMD AABB + Möller–Trumbore |
| Vertex weld / merge | `O(N)` | 3D spatial hash grid (never `O(N²)`) |
| Selection iteration | `O(selected)` | 64-bit word `BitSet` using hardware `TZCNT`/`CTZ` |

## 3. Future Roadmap Readiness (No Kernel Rewrite Needed)

The core data model was designed up front for upcoming domains:

- **Auto & Manual UV Tools:** `AttributeStore` supports named `Corner` and `Vertex` `Vec2` layers (`uv0`, `uv1`, `uv2`), `Edge` seam bitsets (`edge_seam`), `Corner` pinned bitsets (`uv_pinned`), and `uv_island` IDs (`AttrType::U32`), all wired into `DirtyFlags::UVS`.
- **3D Painting (Substance-class):** Multi-layer PBR attribute stacks (`color0`, `paint_roughness`, `paint_metallic`, `paint_height`) + PBVH spatial hit/projection queries + `DirtyFlags::COLORS_PAINT` range streaming.
- **Rigging, Skin Weights & Weight Painting:** Built-in `SkinData`, `SKIN_INDICES4`/`SKIN_WEIGHTS4` columns, `BrushKind::WeightPaint`, rest-pose snapshots, and Zig LBS/DQS deformation kernels.
- **Hybrid CAD + Mesh Editing (`dittoCAD`):** `cad_bridge` ingests tessellated B-Rep bodies directly from `dittoCAD` and stores `CAD_BODY_ID` / `CAD_FACE_ID` provenance per face so mesh picking, selection, and local re-tessellation interoperate with `dittoCAD` without duplicating CAD kernel code.
