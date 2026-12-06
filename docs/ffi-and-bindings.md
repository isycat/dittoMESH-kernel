# Zero-Copy C ABI & Frontend Bindings

`dittomesh` treats **Rust**, **Kotlin JVM (Java 21+ FFM)**, and **Kotlin Native (`cinterop`)** as first-class consumers with zero heap copying across the memory boundary.

## 1. Zero-Copy Memory Contract (`include/dittomesh.h`)

`dm_mesh_sync_render_view(scene, mesh_id, &view)` populates `DmRenderView`:

- `px, py, pz, nx, ny, nz` — direct pointers into pinned SoA float buffers (length = `vertex_count`).
- `tri_indices` — direct pointer into flat `u32` triangle indices (length = `tri_count * 3`).
- `moonshine_vertices` — direct pointer into `DmMoonshineVertex48` (exact **48-byte** stride matching `moonshine.render.MeshData.packVertices`: `f32[3]` position, `u32` octahedral normal, `u32` snorm8 tangent, `u32` unorm8 RGBA color, `f32[6]` UV0/UV1/UV2).
- `dirty_ranges` (`dirty_range_count`) — coalesced `[start, start + count)` vertex ranges modified since the last `dm_mesh_clear_gpu_dirty_ranges`.
- `geometry_generation`, `topology_generation`, `attribute_generation` — monotonic `u64` counters for O(1) dirty detection.

Pointers remain valid until the next topology-mutating call on the same `DmMeshId`.

## 2. Kotlin JVM (Java 21+ FFM `MemorySegment`)

Located in [`bindings/kotlin-jvm/`](../bindings/kotlin-jvm/):
- `DittoMeshNative.kt`: FFM `Linker.nativeLinker()` downcall handles and `StructLayout` definitions matching `include/dittomesh.h`.
- `DittoMesh.kt`: Idiomatic `DittoScene` / `ZeroCopyRenderView` API wrapping native pointers with `MemorySegment.reinterpret(...)`.
- `MoonshineBridge.kt`: Direct dirty-slice iterator (`MoonshineBridge.forEachDirtyVertexSlice`) for staging partial 48-byte vertex updates into `moonshine.gpu.GpuBuffer` inside a `moonshine.editor.extension.EditorExtension` (`ViewMeshes` / `ViewTool`).
- `FfmSmokeTest.java`: Verified end-to-end against `dittomesh.dll` on JDK 21 (`--enable-preview --enable-native-access=ALL-UNNAMED`).

## 3. Kotlin Native (`cinterop`)

Located in [`bindings/kotlin-native/`](../bindings/kotlin-native/):
- `dittomesh.def`: Points Kotlin Native `cinterop` directly at `include/dittomesh.h` and static `libdittomesh.a`.
- `DittoMeshNative.kt`: Idiomatic wrapper over generated `dittomesh.cinterop.*` symbols.

## 4. `dittoCAD` Hybrid CAD Integration

`dm_cad_ingest_tessellation(...)` accepts tessellated positions, optional normals, triangle indices, and per-triangle B-Rep face IDs directly from `dittoCAD`'s kernel. Use `dm_cad_provenance_of_face(...)` on any picked mesh face (e.g. from `dm_mesh_raycast`) to route parametric CAD edits back to `dittoCAD`, and `dm_cad_select_by_face(...)` to select all mesh triangles originating from a CAD B-Rep face.
