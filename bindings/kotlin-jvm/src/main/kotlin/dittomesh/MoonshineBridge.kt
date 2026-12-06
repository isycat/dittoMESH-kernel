package dittomesh

import java.lang.foreign.MemorySegment

/**
 * Direct zero-copy streaming helper for `moonshine.render` (`VERTEX_BYTES = 48`) and `dittoCAD`.
 *
 * Usage inside a `moonshine.editor.extension.EditorExtension` (`ViewMeshes` / `ViewTool`):
 * 1. Call `val view = scene.syncRenderView(meshId)` once per frame on the render/update boundary.
 * 2. If `view.topologyGeneration != lastTopologyGen`, upload `view.triIndices` (`triCount * 12L` bytes)
 *    and full `view.moonshineVertices` (`vertexCount * 48L` bytes) to the Vulkan/WebGPU `GpuBuffer`.
 * 3. Otherwise, iterate [forEachDirtyVertexSlice] to upload ONLY the modified 48-byte vertex slices
 *    directly from the native [MemorySegment] into the GPU staging buffer (zero JVM heap copy, zero GC).
 * 4. Call `scene.clearGpuDirtyRanges(meshId)` once staged.
 */
object MoonshineBridge {
    const val VERTEX_STRIDE_BYTES: Long = DittoMeshNative.MOONSHINE_VERTEX_BYTES

    /**
     * Invokes [upload] for every contiguous dirty byte range `(byteOffset, byteSlice)` in [view].
     * Each `byteSlice` is a zero-copy view directly over native off-heap memory.
     */
    inline fun forEachDirtyVertexSlice(
        view: ZeroCopyRenderView,
        upload: (dstByteOffset: Long, srcSegment: MemorySegment) -> Unit,
    ) {
        for (range in view.dirtyRanges) {
            if (range.count <= 0) continue
            val byteOffset = range.start.toLong() * VERTEX_STRIDE_BYTES
            val byteLength = range.count.toLong() * VERTEX_STRIDE_BYTES
            val slice = view.moonshineVertices.asSlice(byteOffset, byteLength)
            upload(byteOffset, slice)
        }
    }
}
