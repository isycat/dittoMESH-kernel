package dittomesh

import java.lang.foreign.Arena
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout
import java.nio.file.Path

enum class MeshMode(val code: Int) {
    Object(0), Edit(1), Sculpt(2), UvEdit(3), Paint(4), WeightPaint(5),
}

enum class BrushKind(val code: Int) {
    Draw(0), Clay(1), ClayStrips(2), Inflate(3), Smooth(4), Grab(5),
    Pinch(6), Crease(7), Flatten(8), Scrape(9), Fill(10), Mask(11), WeightPaint(12),
    Elastic(13), SnakeHook(14), Twist(15), SlideRelax(16), FaceSet(17),
    DrawSharp(18), Layer(19), Thumb(20), Nudge(21), Blob(22), Pose(23),
    Boundary(24), Cloth(25), VertexPaint(26), PaintSmear(27),
    MultiPlaneScrape(28), SceneProject(29), Simplify(30),
}

enum class FalloffCurve(val code: Int) {
    Smooth(0), Sphere(1), Root(2), Sharp(3), Linear(4), Constant(5),
}

data class DirtyRange(val start: Int, val count: Int)

data class DabResult(val touchedLeaves: Int, val modifiedVertices: Int)

data class EditResult(val vertCount: Int, val edgeCount: Int, val faceCount: Int, val triCount: Int)

data class RayHit(
    val t: Float,
    val triIndex: Int,
    val faceIndex: Int,
    val posX: Float, val posY: Float, val posZ: Float,
    val normX: Float, val normY: Float, val normZ: Float,
)

data class SceneRayHit(
    val meshId: Long,
    val hit: RayHit,
)

/**
 * Zero-copy native view into a mesh's Edit/Sculpt/UV overlay buffers (wireframes, edge flags,
 * packed selection bitsets, UV0, vertex colors, sculpt mask, and face-set IDs).
 */
class EditOverlayView(
    val edgePairs: MemorySegment,
    val edgeFlags: MemorySegment,
    val edgeCount: Int,
    val vertSelectWords: MemorySegment,
    val vertSelectWordCount: Int,
    val faceSelectWords: MemorySegment,
    val faceSelectWordCount: Int,
    val uv0Xy: MemorySegment?,
    val color0Rgba: MemorySegment?,
    val sculptMask: MemorySegment?,
    val faceSet: MemorySegment?,
    val vertexCount: Int,
    val faceCount: Int,
)

/**
 * Zero-copy native view into a mesh's off-heap buffers.
 *
 * [moonshineVertices] points directly at native 48-byte vertices matching `moonshine.render.MeshData.packVertices`
 * (`VERTEX_BYTES = 48`), ready for partial GPU staging-buffer uploads strictly over [dirtyRanges].
 */
class ZeroCopyRenderView(
    val px: MemorySegment,
    val py: MemorySegment,
    val pz: MemorySegment,
    val triIndices: MemorySegment,
    val moonshineVertices: MemorySegment,
    val dirtyRanges: List<DirtyRange>,
    val vertexCount: Int,
    val triCount: Int,
    val geometryGeneration: Long,
    val topologyGeneration: Long,
    val attributeGeneration: Long,
)

/** High-level zero-GC Kotlin JVM session over `dittomesh`. */
class DittoScene(private val native: DittoMeshNative) : AutoCloseable {
    private val scenePtr: MemorySegment = native.dmSceneCreate.invokeExact() as MemorySegment
    private val scratchArena: Arena = Arena.ofConfined()
    private val viewStruct: MemorySegment = scratchArena.allocate(DittoMeshNative.RENDER_VIEW_LAYOUT)
    private val overlayStruct: MemorySegment = scratchArena.allocate(DittoMeshNative.EDIT_OVERLAY_VIEW_LAYOUT)
    private val mat4Buf: MemorySegment = scratchArena.allocate(64L)
    private val brushStruct: MemorySegment = scratchArena.allocate(DittoMeshNative.BRUSH_PARAMS_LAYOUT)

    companion object {
        fun open(libraryPath: Path): DittoScene = DittoScene(DittoMeshNative(libraryPath))
    }

    fun abiVersion(): Int = native.dmAbiVersion.invokeExact() as Int

    fun createCube(size: Float = 2f): Long = native.dmMeshCreateCube.invokeExact(scenePtr, size) as Long

    fun createSculptGrid(width: Float, depth: Float, cols: Int, rows: Int): Long =
        native.dmMeshCreateSculptGrid.invokeExact(scenePtr, width, depth, cols, rows) as Long

    fun createIcosphere(radius: Float, subdivisions: Int): Long =
        native.dmMeshCreateIcosphere.invokeExact(scenePtr, radius, subdivisions) as Long

    fun setMode(meshId: Long, mode: MeshMode) {
        val ok = native.dmMeshSetMode.invokeExact(scenePtr, meshId, mode.code) as Int
        check(ok == 1) { "Failed to set mode $mode on mesh $meshId" }
    }

    fun beginSculptStroke(meshId: Long, kind: BrushKind, cx: Float, cy: Float, cz: Float) {
        val _ = native.dmSculptBeginStroke.invokeExact(scenePtr, meshId, kind.code, cx, cy, cz) as Int
    }

    fun sculptDab(
        meshId: Long,
        cx: Float, cy: Float, cz: Float,
        nx: Float, ny: Float, nz: Float,
        kind: BrushKind,
        radius: Float,
        strength: Float,
        falloff: FalloffCurve = FalloffCurve.Smooth,
        secondary: Float = 0.5f,
        invert: Boolean = false,
        symmetryMask: Int = 0,
        radialX: Int = 1,
        radialY: Int = 1,
        radialZ: Int = 1,
    ): DabResult {
        brushStruct.set(ValueLayout.JAVA_INT, 0, kind.code)
        brushStruct.set(ValueLayout.JAVA_INT, 4, falloff.code)
        brushStruct.set(ValueLayout.JAVA_FLOAT, 8, radius)
        brushStruct.set(ValueLayout.JAVA_FLOAT, 12, strength)
        brushStruct.set(ValueLayout.JAVA_FLOAT, 16, secondary)
        brushStruct.set(ValueLayout.JAVA_INT, 20, if (invert) 1 else 0)
        brushStruct.set(ValueLayout.JAVA_INT, 24, symmetryMask)
        brushStruct.set(ValueLayout.JAVA_INT, 28, radialX)
        brushStruct.set(ValueLayout.JAVA_INT, 32, radialY)
        brushStruct.set(ValueLayout.JAVA_INT, 36, radialZ)
        val res = native.dmSculptDab.invokeExact(
            scratchArena as java.lang.foreign.SegmentAllocator,
            scenePtr, meshId, cx, cy, cz, nx, ny, nz, brushStruct,
        ) as MemorySegment
        return DabResult(
            touchedLeaves = res.get(ValueLayout.JAVA_INT, 0),
            modifiedVertices = res.get(ValueLayout.JAVA_INT, 4),
        )
    }

    fun endSculptStroke(meshId: Long) {
        val _ = native.dmSculptEndStroke.invokeExact(scenePtr, meshId) as Int
    }

    fun syncRenderView(meshId: Long): ZeroCopyRenderView {
        val ok = native.dmMeshSyncRenderView.invokeExact(scenePtr, meshId, viewStruct) as Int
        check(ok == 1) { "Failed to sync render view for mesh $meshId" }

        val vCount = viewStruct.get(ValueLayout.JAVA_INT, 72)
        val tCount = viewStruct.get(ValueLayout.JAVA_INT, 76)
        val dCount = viewStruct.get(ValueLayout.JAVA_INT, 80)

        val pxPtr = viewStruct.get(ValueLayout.ADDRESS, 0).reinterpret(vCount.toLong() * 4L)
        val pyPtr = viewStruct.get(ValueLayout.ADDRESS, 8).reinterpret(vCount.toLong() * 4L)
        val pzPtr = viewStruct.get(ValueLayout.ADDRESS, 16).reinterpret(vCount.toLong() * 4L)
        val idxPtr = viewStruct.get(ValueLayout.ADDRESS, 48).reinterpret(tCount.toLong() * 12L)
        val mvPtr = viewStruct.get(ValueLayout.ADDRESS, 56).reinterpret(vCount.toLong() * DittoMeshNative.MOONSHINE_VERTEX_BYTES)
        val dirtyPtr = viewStruct.get(ValueLayout.ADDRESS, 64).reinterpret(dCount.toLong() * 8L)

        val ranges = List(dCount) { i ->
            DirtyRange(
                start = dirtyPtr.get(ValueLayout.JAVA_INT, i.toLong() * 8L),
                count = dirtyPtr.get(ValueLayout.JAVA_INT, i.toLong() * 8L + 4L),
            )
        }
        return ZeroCopyRenderView(
            px = pxPtr,
            py = pyPtr,
            pz = pzPtr,
            triIndices = idxPtr,
            moonshineVertices = mvPtr,
            dirtyRanges = ranges,
            vertexCount = vCount,
            triCount = tCount,
            geometryGeneration = viewStruct.get(ValueLayout.JAVA_LONG, 88),
            topologyGeneration = viewStruct.get(ValueLayout.JAVA_LONG, 96),
            attributeGeneration = viewStruct.get(ValueLayout.JAVA_LONG, 104),
        )
    }

    fun clearGpuDirtyRanges(meshId: Long) {
        val _ = native.dmMeshClearGpuDirtyRanges.invokeExact(scenePtr, meshId) as Int
    }

    fun undo(meshId: Long): Boolean = (native.dmMeshUndo.invokeExact(scenePtr, meshId) as Int) != 0
    fun redo(meshId: Long): Boolean = (native.dmMeshRedo.invokeExact(scenePtr, meshId) as Int) != 0

    fun uvUnwrapSlim(meshId: Long, iterations: Int = 6, margin: Float = 0.02f): Int =
        native.dmUvUnwrapSlim.invokeExact(scenePtr, meshId, iterations, margin) as Int

    fun uvSmartProject(meshId: Long, angleLimitRad: Float = 1.15f, margin: Float = 0.02f): Int =
        native.dmUvSmartProject.invokeExact(scenePtr, meshId, angleLimitRad, margin) as Int

    fun uvAutoSeams(meshId: Long, angleDeg: Float = 60f): Int =
        native.dmUvAutoSeams.invokeExact(scenePtr, meshId, angleDeg) as Int

    fun uvPackUdim(meshId: Long, tileCount: Int = 2, margin: Float = 0.02f): Int =
        native.dmUvPackUdim.invokeExact(scenePtr, meshId, tileCount, margin) as Int

    fun paintVertexDab(
        meshId: Long, cx: Float, cy: Float, cz: Float, nx: Float, ny: Float, nz: Float,
        brushKind: Int = 0, blendMode: Int = 0, falloff: Int = 0,
        r: Float, g: Float, b: Float, a: Float = 1f,
        radius: Float, strength: Float = 0.8f, symmetry: Int = 0,
    ): Int = native.dmPaintVertexDab.invokeExact(
        scenePtr, meshId, cx, cy, cz, nx, ny, nz, brushKind, blendMode, falloff, r, g, b, a, radius, strength, symmetry,
    ) as Int

    fun weightPaintDab(
        meshId: Long, cx: Float, cy: Float, cz: Float, nx: Float, ny: Float, nz: Float,
        group: Short, mirrorGroup: Int = -1,
        brushKind: Int = 0, blendMode: Int = 0, falloff: Int = 0,
        targetWeight: Float = 1f, radius: Float = 0.5f, strength: Float = 0.8f,
        autoNormalize: Boolean = true, xMirror: Boolean = false,
    ): Int = native.dmWeightPaintDab.invokeExact(
        scenePtr, meshId, cx, cy, cz, nx, ny, nz, group, mirrorGroup, brushKind, blendMode, falloff,
        targetWeight, radius, strength, if (autoNormalize) 1 else 0, if (xMirror) 1 else 0,
    ) as Int

    fun weightNormalizeAll(meshId: Long, lockActiveGroup: Int = -1): Int =
        native.dmWeightNormalizeAll.invokeExact(scenePtr, meshId, lockActiveGroup) as Int

    fun createSkeleton(): MemorySegment = native.dmSkeletonCreate.invokeExact() as MemorySegment
    fun destroySkeleton(skelPtr: MemorySegment) { native.dmSkeletonDestroy.invokeExact(skelPtr) }
    fun skeletonAddBone(
        skelPtr: MemorySegment, parentOrNeg1: Int,
        hx: Float, hy: Float, hz: Float, tx: Float, ty: Float, tz: Float, roll: Float = 0f,
    ): Short = native.dmSkeletonAddBone.invokeExact(skelPtr, parentOrNeg1, hx, hy, hz, tx, ty, tz, roll) as Short
    fun skeletonRecalculateRoll(skelPtr: MemorySegment, mode: Int, cx: Float = 0f, cy: Float = 0f, cz: Float = 0f): Int =
        native.dmSkeletonRecalculateRoll.invokeExact(skelPtr, mode, cx, cy, cz) as Int
    fun skeletonComputeEnvelopeWeights(skelPtr: MemorySegment, meshId: Long): Boolean =
        (native.dmSkeletonComputeEnvelopeWeights.invokeExact(skelPtr, scenePtr, meshId) as Int) != 0
    fun skeletonComputeHeatWeights(skelPtr: MemorySegment, meshId: Long, diffusionStrength: Int = 6): Boolean =
        (native.dmSkeletonComputeHeatWeights.invokeExact(skelPtr, scenePtr, meshId, diffusionStrength) as Int) != 0
    fun skeletonEvaluateAndSkin(skelPtr: MemorySegment, meshId: Long, useDqs: Boolean = true): Boolean =
        (native.dmSkeletonEvaluateAndSkin.invokeExact(skelPtr, scenePtr, meshId, if (useDqs) 1 else 0) as Int) != 0
    fun skeletonDeformBBones(skelPtr: MemorySegment, meshId: Long): Boolean =
        (native.dmSkeletonDeformBBones.invokeExact(skelPtr, scenePtr, meshId) as Int) != 0

    fun createMaterialGraph(): MemorySegment = native.dmMatGraphCreate.invokeExact() as MemorySegment
    fun destroyMaterialGraph(graphPtr: MemorySegment) { native.dmMatGraphDestroy.invokeExact(graphPtr) }

    fun createMaterialStack(width: Int, height: Int): MemorySegment =
        native.dmMatStackCreate.invokeExact(width, height) as MemorySegment
    fun destroyMaterialStack(stackPtr: MemorySegment) { native.dmMatStackDestroy.invokeExact(stackPtr) }
    fun addProceduralLayerFromGraph(stackPtr: MemorySegment, graphPtr: MemorySegment): Int =
        native.dmMatStackAddProceduralLayerFromGraph.invokeExact(stackPtr, graphPtr) as Int
    fun setMaterialLayerProjection(stackPtr: MemorySegment, layerId: Int, projMode: Int, tiling: Float = 1f, hardness: Float = 4f): Boolean =
        (native.dmMatStackSetLayerProjection.invokeExact(stackPtr, layerId, projMode, tiling, hardness) as Int) != 0
    fun undoMaterialStack(stackPtr: MemorySegment): Boolean =
        (native.dmMatStackUndo.invokeExact(stackPtr) as Int) != 0
    fun redoMaterialStack(stackPtr: MemorySegment): Boolean =
        (native.dmMatStackRedo.invokeExact(stackPtr) as Int) != 0
    fun setMaterialStackColorFormat(stackPtr: MemorySegment, colorDepth: Int, colorSpace: Int, hdrUnclamped: Boolean = true): Boolean =
        (native.dmMatStackSetColorFormat.invokeExact(stackPtr, colorDepth, colorSpace, if (hdrUnclamped) 1 else 0) as Int) != 0
    fun registerCustomChannel(
        stackPtr: MemorySegment, name: String,
        r: Float = 0f, g: Float = 0f, b: Float = 0f, a: Float = 1f,
        colorDepth: Int = 3, colorSpace: Int = 0, hdrUnclamped: Boolean = true,
    ): Boolean {
        val cName = scratchArena.allocateUtf8String(name)
        return (native.dmMatStackRegisterCustomChannel.invokeExact(
            stackPtr, cName, r, g, b, a, colorDepth, colorSpace, if (hdrUnclamped) 1 else 0,
        ) as Int) != 0
    }
    fun planarSplit(
        meshId: Long,
        ox: Float, oy: Float, oz: Float, nx: Float, ny: Float, nz: Float,
        capHoles: Boolean = true,
    ): Pair<Long, Long>? {
        val posOut = scratchArena.allocate(ValueLayout.JAVA_LONG)
        val negOut = scratchArena.allocate(ValueLayout.JAVA_LONG)
        val ok = (native.dmPlanarSplit.invokeExact(
            scenePtr, meshId, ox, oy, oz, nx, ny, nz, if (capHoles) 1 else 0, posOut, negOut,
        ) as Int) != 0
        return if (ok) posOut.get(ValueLayout.JAVA_LONG, 0L) to negOut.get(ValueLayout.JAVA_LONG, 0L) else null
    }
    fun booleanSplit(meshA: Long, meshB: Long): Pair<Long, Long>? {
        val outA = scratchArena.allocate(ValueLayout.JAVA_LONG)
        val outB = scratchArena.allocate(ValueLayout.JAVA_LONG)
        val ok = (native.dmBooleanSplit.invokeExact(scenePtr, meshA, meshB, outA, outB) as Int) != 0
        return if (ok) outA.get(ValueLayout.JAVA_LONG, 0L) to outB.get(ValueLayout.JAVA_LONG, 0L) else null
    }
    fun bakeMaterialMeshMaps(stackPtr: MemorySegment, meshId: Long, aoRays: Int = 16, seamDilationPx: Int = 4): Boolean =
        (native.dmMatStackBakeMeshMaps.invokeExact(stackPtr, scenePtr, meshId, aoRays, seamDilationPx) as Int) != 0
    fun evaluateMaterialStack(stackPtr: MemorySegment): Boolean =
        (native.dmMatStackEvaluateDirty.invokeExact(stackPtr) as Int) != 0

    // --- Selection & Topological Traversal Engine (ditto3D) ---
    fun selectConvert(meshId: Long, fromDomain: Int, toDomain: Int, mode: Int = 0): Int =
        native.dmSelectConvert.invokeExact(scenePtr, meshId, fromDomain, toDomain, mode) as Int
    fun selectRegionBoundaryLoop(meshId: Long): Int =
        native.dmSelectRegionBoundaryLoop.invokeExact(scenePtr, meshId) as Int
    fun selectLoopInnerRegion(meshId: Long, pickSmaller: Boolean = true): Int =
        native.dmSelectLoopInnerRegion.invokeExact(scenePtr, meshId, if (pickSmaller) 1 else 0) as Int
    fun selectEdgeChain(meshId: Long, startEdge: Int, maxTurnAngleRad: Float = 0.785f, stopAtJunctions: Boolean = false, stopAtSeams: Boolean = false, stopAtSharp: Boolean = false): Int =
        native.dmSelectEdgeChain.invokeExact(scenePtr, meshId, startEdge, maxTurnAngleRad, if (stopAtJunctions) 1 else 0, if (stopAtSeams) 1 else 0, if (stopAtSharp) 1 else 0) as Int
    fun selectEdgeLoop(meshId: Long, startEdge: Int, stopAtSeams: Boolean = false, stopAtSharp: Boolean = false): Int =
        native.dmSelectEdgeLoop.invokeExact(scenePtr, meshId, startEdge, if (stopAtSeams) 1 else 0, if (stopAtSharp) 1 else 0) as Int
    fun selectEdgeRingNth(meshId: Long, startEdge: Int, stepNth: Int = 1, offset: Int = 0): Int =
        native.dmSelectEdgeRingNth.invokeExact(scenePtr, meshId, startEdge, stepNth, offset) as Int
    fun selectFaceLoop(meshId: Long, startFace: Int, guideEdge: Int): Int =
        native.dmSelectFaceLoop.invokeExact(scenePtr, meshId, startFace, guideEdge) as Int
    fun selectLinkedFlatFaces(meshId: Long, seedFace: Int, maxAngleRad: Float = 0.087f, coplanarOnly: Boolean = false): Int =
        native.dmSelectLinkedFlatFaces.invokeExact(scenePtr, meshId, seedFace, maxAngleRad, if (coplanarOnly) 1 else 0) as Int
    fun selectLinkedDelimited(meshId: Long, domain: Int, seed: Int, delimitFlags: Int = 0, normalAngleRad: Float = 0.5f): Int =
        native.dmSelectLinkedDelimited.invokeExact(scenePtr, meshId, domain, seed, delimitFlags, normalAngleRad) as Int
    fun selectMore(meshId: Long, domain: Int, faceStep: Boolean = false): Int =
        native.dmSelectMore.invokeExact(scenePtr, meshId, domain, if (faceStep) 1 else 0) as Int
    fun selectLess(meshId: Long, domain: Int, faceStep: Boolean = false): Int =
        native.dmSelectLess.invokeExact(scenePtr, meshId, domain, if (faceStep) 1 else 0) as Int
    fun selectSimilar(meshId: Long, domain: Int, kind: Int, compare: Int = 0, threshold: Float = 0.01f): Int =
        native.dmSelectSimilar.invokeExact(scenePtr, meshId, domain, kind, compare, threshold) as Int
    fun selectByTrait(meshId: Long, kind: Int, param: Float = 0f): Int =
        native.dmSelectByTrait.invokeExact(scenePtr, meshId, kind, param) as Int
    fun selectMirror(meshId: Long, domain: Int, axis: Int = 0, extend: Boolean = true): Int =
        native.dmSelectMirror.invokeExact(scenePtr, meshId, domain, axis, if (extend) 1 else 0) as Int

    // --- Blender 5.3 Menu Algorithms (Normals, Clean Up, Topology, Sculpt/UV Menus) ---
    fun recomputeNormalsFull(meshId: Long): Boolean =
        (native.dmNormalsRecomputeFull.invokeExact(scenePtr, meshId) as Int) != 0
    fun computeWeightedNormals(meshId: Long, mode: Int = 2, weightPower: Float = 1f): Int =
        native.dmNormalsWeighted.invokeExact(scenePtr, meshId, mode, weightPower) as Int
    fun smoothNormals(meshId: Long, factor: Float = 0.5f, iterations: Int = 1): Int =
        native.dmNormalsSmooth.invokeExact(scenePtr, meshId, factor, iterations) as Int
    fun spherizeNormals(meshId: Long, cx: Float, cy: Float, cz: Float, factor: Float = 1f): Int =
        native.dmNormalsSpherize.invokeExact(scenePtr, meshId, cx, cy, cz, factor) as Int
    fun shadeAutoSmooth(meshId: Long, angleRad: Float = 0.5236f): Int =
        native.dmShadeAutoSmooth.invokeExact(scenePtr, meshId, angleRad) as Int
    fun makePlanarFaces(meshId: Long, factor: Float = 0.5f, iterations: Int = 4): Int =
        native.dmCleanMakePlanarFaces.invokeExact(scenePtr, meshId, factor, iterations) as Int
    fun snapToSymmetry(meshId: Long, axis: Int = 0, threshold: Float = 0.01f, factor: Float = 1f, posToNeg: Boolean = false): Int =
        native.dmMeshSnapToSymmetry.invokeExact(scenePtr, meshId, axis, threshold, factor, if (posToNeg) 1 else 0) as Int
    fun setOrigin(meshId: Long, mode: Int = 0): Boolean =
        (native.dmMeshSetOrigin.invokeExact(scenePtr, meshId, mode) as Int) != 0
    fun rotateEdge(meshId: Long, edgeId: Int, cw: Boolean = true): Boolean =
        (native.dmEdgeRotate.invokeExact(scenePtr, meshId, edgeId, if (cw) 1 else 0) as Int) != 0
    fun beautifyFill(meshId: Long, maxAngleRad: Float = 0.7854f, maxPasses: Int = 4): Int =
        native.dmFaceBeautifyFill.invokeExact(scenePtr, meshId, maxAngleRad, maxPasses) as Int
    fun selectSideOfActive(meshId: Long, domain: Int, activeIdx: Int, axis: Int = 0, positiveSide: Boolean = true, threshold: Float = 1e-4f): Int =
        native.dmSelectSideOfActive.invokeExact(scenePtr, meshId, domain, activeIdx, axis, if (positiveSide) 1 else 0, threshold) as Int
    fun maskSharpen(meshId: Long, contrast: Float = 1f): Int =
        native.dmSculptMaskSharpen.invokeExact(scenePtr, meshId, contrast) as Int
    fun faceSetFromMasked(meshId: Long, threshold: Float = 0.5f, newFaceSetId: Int = 1): Int =
        native.dmSculptFaceSetFromMasked.invokeExact(scenePtr, meshId, threshold, newFaceSetId) as Int
    fun uvRandomizeIslands(meshId: Long, offU: Float, offV: Float, maxRotRad: Float, scaleMin: Float, scaleMax: Float, seed: Int): Int =
        native.dmUvRandomizeIslands.invokeExact(scenePtr, meshId, offU, offV, maxRotRad, scaleMin, scaleMax, seed) as Int

    // --- Primitives, Curves/Metaballs, Dual Mesh, Data Transfer, Transforms & Interchange ---
    fun createUvSphere(radius: Float = 1f, segments: Int = 32, rings: Int = 16): Long =
        native.dmMeshCreateUvSphere.invokeExact(scenePtr, radius, segments, rings) as Long
    fun createCylinder(radius: Float = 1f, depth: Float = 2f, vertices: Int = 32, capEnds: Boolean = true): Long =
        native.dmMeshCreateCylinder.invokeExact(scenePtr, radius, depth, vertices, if (capEnds) 1 else 0) as Long
    fun createCone(radiusBottom: Float = 1f, radiusTop: Float = 0f, depth: Float = 2f, vertices: Int = 32, capEnds: Boolean = true): Long =
        native.dmMeshCreateCone.invokeExact(scenePtr, radiusBottom, radiusTop, depth, vertices, if (capEnds) 1 else 0) as Long
    fun createCapsule(radius: Float = 0.5f, height: Float = 1f, segments: Int = 24, hemiRings: Int = 8): Long =
        native.dmMeshCreateCapsule.invokeExact(scenePtr, radius, height, segments, hemiRings) as Long
    fun dualMesh(meshId: Long): Long =
        native.dmMeshDual.invokeExact(scenePtr, meshId) as Long
    fun transferData(sourceId: Long, targetId: Long, flags: Int = 0x3F, maxDistance: Float = 0f): Int =
        native.dmMeshTransferData.invokeExact(scenePtr, sourceId, targetId, flags, maxDistance) as Int
    fun applyTransform(meshId: Long): Boolean =
        (native.dmMeshApplyTransform.invokeExact(scenePtr, meshId) as Int) != 0

    // --- Multi-Object Scene, Zero-Copy Edit Overlays, Interactive Gizmo Drag & Screen-Space Picking ---
    fun sceneMeshCount(): Int = native.dmSceneMeshCount.invokeExact(scenePtr) as Int

    fun sceneMeshIds(): LongArray {
        val count = sceneMeshCount()
        if (count == 0) return LongArray(0)
        val buf = scratchArena.allocate(count.toLong() * 8L)
        val written = native.dmSceneMeshIds.invokeExact(scenePtr, buf, count) as Int
        return LongArray(written) { i -> buf.get(ValueLayout.JAVA_LONG, i.toLong() * 8L) }
    }

    fun duplicateMesh(meshId: Long): Long = native.dmSceneDuplicateMesh.invokeExact(scenePtr, meshId) as Long

    fun setTransform(meshId: Long, mat4ColMajor: FloatArray): Boolean {
        require(mat4ColMajor.size == 16)
        for (i in 0 until 16) mat4Buf.set(ValueLayout.JAVA_FLOAT, i.toLong() * 4L, mat4ColMajor[i])
        return (native.dmMeshSetTransform.invokeExact(scenePtr, meshId, mat4Buf) as Int) != 0
    }

    fun getTransform(meshId: Long): FloatArray? {
        val ok = (native.dmMeshGetTransform.invokeExact(scenePtr, meshId, mat4Buf) as Int) != 0
        if (!ok) return null
        return FloatArray(16) { i -> mat4Buf.get(ValueLayout.JAVA_FLOAT, i.toLong() * 4L) }
    }

    fun setVisible(meshId: Long, visible: Boolean): Boolean =
        (native.dmMeshSetVisible.invokeExact(scenePtr, meshId, if (visible) 1 else 0) as Int) != 0

    fun raycastScene(
        ox: Float, oy: Float, oz: Float,
        dx: Float, dy: Float, dz: Float,
        tMax: Float = 1e6f,
    ): SceneRayHit? {
        val res = native.dmSceneRaycast.invokeExact(
            scratchArena as java.lang.foreign.SegmentAllocator,
            scenePtr, ox, oy, oz, dx, dy, dz, tMax,
        ) as MemorySegment
        val hitFlag = res.get(ValueLayout.JAVA_INT, 8L + 20L)
        if (hitFlag == 0) return null
        val mid = res.get(ValueLayout.JAVA_LONG, 0L)
        return SceneRayHit(
            meshId = mid,
            hit = RayHit(
                t = res.get(ValueLayout.JAVA_FLOAT, 8L + 0L),
                triIndex = res.get(ValueLayout.JAVA_INT, 8L + 12L),
                faceIndex = res.get(ValueLayout.JAVA_INT, 8L + 16L),
                posX = res.get(ValueLayout.JAVA_FLOAT, 8L + 24L),
                posY = res.get(ValueLayout.JAVA_FLOAT, 8L + 28L),
                posZ = res.get(ValueLayout.JAVA_FLOAT, 8L + 32L),
                normX = res.get(ValueLayout.JAVA_FLOAT, 8L + 36L),
                normY = res.get(ValueLayout.JAVA_FLOAT, 8L + 40L),
                normZ = res.get(ValueLayout.JAVA_FLOAT, 8L + 44L),
            ),
        )
    }

    fun syncEditOverlay(meshId: Long): EditOverlayView {
        val ok = (native.dmMeshSyncEditOverlay.invokeExact(scenePtr, meshId, overlayStruct) as Int)
        check(ok == 1) { "Failed to sync edit overlay for mesh $meshId" }
        val edgeCount = overlayStruct.get(ValueLayout.JAVA_INT, 16L)
        val vsWords = overlayStruct.get(ValueLayout.JAVA_INT, 32L)
        val fsWords = overlayStruct.get(ValueLayout.JAVA_INT, 36L)
        val vCount = overlayStruct.get(ValueLayout.JAVA_INT, 80L)
        val fCount = overlayStruct.get(ValueLayout.JAVA_INT, 84L)
        val uvRaw = overlayStruct.get(ValueLayout.ADDRESS, 48L)
        val colRaw = overlayStruct.get(ValueLayout.ADDRESS, 56L)
        val maskRaw = overlayStruct.get(ValueLayout.ADDRESS, 64L)
        val fsetRaw = overlayStruct.get(ValueLayout.ADDRESS, 72L)
        return EditOverlayView(
            edgePairs = overlayStruct.get(ValueLayout.ADDRESS, 0L).reinterpret(edgeCount.toLong() * 8L),
            edgeFlags = overlayStruct.get(ValueLayout.ADDRESS, 8L).reinterpret(edgeCount.toLong()),
            edgeCount = edgeCount,
            vertSelectWords = overlayStruct.get(ValueLayout.ADDRESS, 24L).reinterpret(vsWords.toLong() * 8L),
            vertSelectWordCount = vsWords,
            faceSelectWords = overlayStruct.get(ValueLayout.ADDRESS, 40L).reinterpret(fsWords.toLong() * 8L),
            faceSelectWordCount = fsWords,
            uv0Xy = if (uvRaw.address() == 0L) null else uvRaw.reinterpret(vCount.toLong() * 8L),
            color0Rgba = if (colRaw.address() == 0L) null else colRaw.reinterpret(vCount.toLong() * 16L),
            sculptMask = if (maskRaw.address() == 0L) null else maskRaw.reinterpret(vCount.toLong() * 4L),
            faceSet = if (fsetRaw.address() == 0L) null else fsetRaw.reinterpret(fCount.toLong() * 4L),
            vertexCount = vCount,
            faceCount = fCount,
        )
    }

    fun beginTransformDrag(meshId: Long): Int =
        native.dmEditBeginTransform.invokeExact(scenePtr, meshId) as Int

    fun updateTransformDrag(meshId: Long, deltaMat4ColMajor: FloatArray): Int {
        require(deltaMat4ColMajor.size == 16)
        for (i in 0 until 16) mat4Buf.set(ValueLayout.JAVA_FLOAT, i.toLong() * 4L, deltaMat4ColMajor[i])
        return native.dmEditUpdateTransform.invokeExact(scenePtr, meshId, mat4Buf) as Int
    }

    fun endTransformDrag(meshId: Long): Boolean =
        (native.dmEditEndTransform.invokeExact(scenePtr, meshId) as Int) != 0

    fun cancelTransformDrag(meshId: Long): Boolean =
        (native.dmEditCancelTransform.invokeExact(scenePtr, meshId) as Int) != 0

    fun selectBoxNdc(
        meshId: Long, viewProjColMajor: FloatArray, domain: Int,
        minX: Float, minY: Float, maxX: Float, maxY: Float,
        opMode: Int = 0, xray: Boolean = true,
    ): Int {
        require(viewProjColMajor.size == 16)
        for (i in 0 until 16) mat4Buf.set(ValueLayout.JAVA_FLOAT, i.toLong() * 4L, viewProjColMajor[i])
        return native.dmSelectBoxNdc.invokeExact(
            scenePtr, meshId, mat4Buf, domain, minX, minY, maxX, maxY, opMode, if (xray) 1 else 0,
        ) as Int
    }

    fun selectCircleNdc(
        meshId: Long, viewProjColMajor: FloatArray, domain: Int,
        cx: Float, cy: Float, radiusNdc: Float, aspect: Float = 1f,
        opMode: Int = 0, xray: Boolean = true,
    ): Int {
        require(viewProjColMajor.size == 16)
        for (i in 0 until 16) mat4Buf.set(ValueLayout.JAVA_FLOAT, i.toLong() * 4L, viewProjColMajor[i])
        return native.dmSelectCircleNdc.invokeExact(
            scenePtr, meshId, mat4Buf, domain, cx, cy, radiusNdc, aspect, opMode, if (xray) 1 else 0,
        ) as Int
    }

    fun selectLassoNdc(
        meshId: Long, viewProjColMajor: FloatArray, domain: Int,
        polyXy: FloatArray, opMode: Int = 0, xray: Boolean = true,
    ): Int {
        require(viewProjColMajor.size == 16 && polyXy.size >= 6 && polyXy.size % 2 == 0)
        for (i in 0 until 16) mat4Buf.set(ValueLayout.JAVA_FLOAT, i.toLong() * 4L, viewProjColMajor[i])
        val polyBuf = scratchArena.allocate(polyXy.size.toLong() * 4L)
        for (i in polyXy.indices) polyBuf.set(ValueLayout.JAVA_FLOAT, i.toLong() * 4L, polyXy[i])
        return native.dmSelectLassoNdc.invokeExact(
            scenePtr, meshId, mat4Buf, domain, polyBuf, polyXy.size / 2, opMode, if (xray) 1 else 0,
        ) as Int
    }

    override fun close() {
        native.dmSceneDestroy.invokeExact(scenePtr)
        scratchArena.close()
        native.close()
    }
}
