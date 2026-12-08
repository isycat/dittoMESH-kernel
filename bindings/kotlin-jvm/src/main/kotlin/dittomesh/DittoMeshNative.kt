package dittomesh

import java.lang.foreign.Arena
import java.lang.foreign.FunctionDescriptor
import java.lang.foreign.Linker
import java.lang.foreign.MemoryLayout
import java.lang.foreign.MemorySegment
import java.lang.foreign.StructLayout
import java.lang.foreign.SymbolLookup
import java.lang.foreign.ValueLayout
import java.lang.invoke.MethodHandle
import java.nio.file.Path

/**
 * Zero-copy Java 21+ Foreign Function & Memory (FFM) bindings for `dittomesh` (`include/dittomesh.h`).
 *
 * Exposes native Rust+Zig SoA arrays, `moonshine` 48-byte packed GPU vertices, and dirty ranges directly as
 * off-heap [MemorySegment] slices with zero GC allocation and zero copies.
 */
class DittoMeshNative(libraryPath: Path) : AutoCloseable {
    private val arena: Arena = Arena.ofShared()
    private val linker: Linker = Linker.nativeLinker()
    private val lookup: SymbolLookup = SymbolLookup.libraryLookup(libraryPath, arena)

    private fun downcall(name: String, descriptor: FunctionDescriptor): MethodHandle =
        linker.downcallHandle(
            lookup.find(name).orElseThrow { UnsatisfiedLinkError("Missing dittomesh symbol: $name") },
            descriptor,
        )

    val dmAbiVersion: MethodHandle = downcall("dm_abi_version", FunctionDescriptor.of(ValueLayout.JAVA_INT))
    val dmZigVersion: MethodHandle = downcall("dm_zig_version", FunctionDescriptor.of(ValueLayout.JAVA_INT))
    val dmSceneCreate: MethodHandle = downcall("dm_scene_create", FunctionDescriptor.of(ValueLayout.ADDRESS))
    val dmSceneDestroy: MethodHandle = downcall("dm_scene_destroy", FunctionDescriptor.ofVoid(ValueLayout.ADDRESS))
    val dmSceneMeshCount: MethodHandle = downcall("dm_scene_mesh_count", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS))

    val dmMeshCreateCube: MethodHandle = downcall(
        "dm_mesh_create_cube",
        FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT),
    )
    val dmMeshCreateSculptGrid: MethodHandle = downcall(
        "dm_mesh_create_sculpt_grid",
        FunctionDescriptor.of(
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_INT,
        ),
    )
    val dmMeshCreateIcosphere: MethodHandle = downcall(
        "dm_mesh_create_icosphere",
        FunctionDescriptor.of(
            ValueLayout.JAVA_LONG,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_INT,
        ),
    )
    val dmMeshSetMode: MethodHandle = downcall(
        "dm_mesh_set_mode",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT),
    )
    val dmMeshSyncRenderView: MethodHandle = downcall(
        "dm_mesh_sync_render_view",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS),
    )
    val dmMeshClearGpuDirtyRanges: MethodHandle = downcall(
        "dm_mesh_clear_gpu_dirty_ranges",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG),
    )
    val dmMeshRaycast: MethodHandle = downcall(
        "dm_mesh_raycast",
        FunctionDescriptor.of(
            RAY_HIT_LAYOUT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT,
        ),
    )
    val dmSculptBeginStroke: MethodHandle = downcall(
        "dm_sculpt_begin_stroke",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
        ),
    )
    val dmSculptDab: MethodHandle = downcall(
        "dm_sculpt_dab",
        FunctionDescriptor.of(
            DAB_RESULT_LAYOUT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.ADDRESS,
        ),
    )
    val dmSculptEndStroke: MethodHandle = downcall(
        "dm_sculpt_end_stroke",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG),
    )
    val dmEditSetSelected: MethodHandle = downcall(
        "dm_edit_set_selected",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_INT,
        ),
    )
    val dmEditSubdivideCatmullClark: MethodHandle = downcall(
        "dm_edit_subdivide_catmull_clark",
        FunctionDescriptor.of(EDIT_RESULT_LAYOUT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT),
    )
    val dmEditExtrudeSelectedFaces: MethodHandle = downcall(
        "dm_edit_extrude_selected_faces",
        FunctionDescriptor.of(
            EDIT_RESULT_LAYOUT,
            ValueLayout.ADDRESS,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT,
        ),
    )
    val dmMeshUndo: MethodHandle = downcall(
        "dm_mesh_undo",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG),
    )
    val dmMeshRedo: MethodHandle = downcall(
        "dm_mesh_redo",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG),
    )
    val dmMeshVoxelRemesh: MethodHandle = downcall(
        "dm_mesh_voxel_remesh",
        FunctionDescriptor.of(EDIT_RESULT_LAYOUT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT),
    )
    val dmMeshDecimateQem: MethodHandle = downcall(
        "dm_mesh_decimate_qem",
        FunctionDescriptor.of(EDIT_RESULT_LAYOUT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT),
    )
    val dmMeshDyntopoRefine: MethodHandle = downcall(
        "dm_mesh_dyntopo_refine",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
        ),
    )
    val dmMultiresAddLevel: MethodHandle = downcall(
        "dm_multires_add_level",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG),
    )
    val dmMultiresSwitchLevel: MethodHandle = downcall(
        "dm_multires_switch_level",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT),
    )
    val dmEditSolidify: MethodHandle = downcall(
        "dm_edit_solidify",
        FunctionDescriptor.of(EDIT_RESULT_LAYOUT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT),
    )
    val dmEditBisectPlane: MethodHandle = downcall(
        "dm_edit_bisect_plane",
        FunctionDescriptor.of(
            EDIT_RESULT_LAYOUT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
        ),
    )
    val dmUvUnwrapSlim: MethodHandle = downcall(
        "dm_uv_unwrap_slim",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT),
    )
    val dmUvSmartProject: MethodHandle = downcall(
        "dm_uv_smart_project",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT),
    )
    val dmUvAutoSeams: MethodHandle = downcall(
        "dm_uv_auto_seams",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT),
    )
    val dmUvPackUdim: MethodHandle = downcall(
        "dm_uv_pack_udim",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT),
    )
    val dmPaintVertexDab: MethodHandle = downcall(
        "dm_paint_vertex_dab",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT,
        ),
    )
    val dmTextureSetCreate: MethodHandle = downcall(
        "dm_texture_set_create",
        FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT),
    )
    val dmTextureSetDestroy: MethodHandle = downcall(
        "dm_texture_set_destroy",
        FunctionDescriptor.ofVoid(ValueLayout.ADDRESS),
    )
    val dmPaintTexture3dDab: MethodHandle = downcall(
        "dm_paint_texture_3d_dab",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT,
        ),
    )
    val dmPaintTextureDilateSeams: MethodHandle = downcall(
        "dm_paint_texture_dilate_seams",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_INT),
    )
    val dmWeightPaintDab: MethodHandle = downcall(
        "dm_weight_paint_dab",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_SHORT, ValueLayout.JAVA_INT,
            ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
        ),
    )
    val dmWeightNormalizeAll: MethodHandle = downcall(
        "dm_weight_normalize_all",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT),
    )

    // --- Skeleton Rigging (FK/IK/Limits/Constraints/B-Bones/Envelope Weights/SIMD Skin) ---
    val dmSkeletonCreate: MethodHandle = downcall("dm_skeleton_create", FunctionDescriptor.of(ValueLayout.ADDRESS))
    val dmSkeletonDestroy: MethodHandle = downcall("dm_skeleton_destroy", FunctionDescriptor.ofVoid(ValueLayout.ADDRESS))
    val dmSkeletonAddBone: MethodHandle = downcall(
        "dm_skeleton_add_bone",
        FunctionDescriptor.of(
            ValueLayout.JAVA_SHORT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
        ),
    )
    val dmSkeletonRecalculateRoll: MethodHandle = downcall(
        "dm_skeleton_recalculate_roll",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
        ),
    )
    val dmSkeletonSetIkLimits: MethodHandle = downcall(
        "dm_skeleton_set_ik_limits",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_SHORT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
        ),
    )
    val dmSkeletonSetBBone: MethodHandle = downcall(
        "dm_skeleton_set_bbone",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_SHORT, ValueLayout.JAVA_INT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
        ),
    )
    val dmSkeletonComputeEnvelopeWeights: MethodHandle = downcall(
        "dm_skeleton_compute_envelope_weights",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG),
    )
    val dmSkeletonEvaluateAndSkin: MethodHandle = downcall(
        "dm_skeleton_evaluate_and_skin",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT),
    )
    val dmSkeletonDeformBBones: MethodHandle = downcall(
        "dm_skeleton_deform_bbones",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG),
    )

    // --- Substance Designer Procedural Material Node Graph ---
    val dmMatGraphCreate: MethodHandle = downcall("dm_mat_graph_create", FunctionDescriptor.of(ValueLayout.ADDRESS))
    val dmMatGraphDestroy: MethodHandle = downcall("dm_mat_graph_destroy", FunctionDescriptor.ofVoid(ValueLayout.ADDRESS))
    val dmMatGraphAddTileGenerator: MethodHandle = downcall(
        "dm_mat_graph_add_tile_generator",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT,
        ),
    )
    val dmMatGraphAddFloodFill: MethodHandle = downcall(
        "dm_mat_graph_add_flood_fill",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT),
    )
    val dmMatGraphAddFloodFillRandom: MethodHandle = downcall(
        "dm_mat_graph_add_flood_fill_random",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT),
    )
    val dmMatGraphAddDistance: MethodHandle = downcall(
        "dm_mat_graph_add_distance",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT,
        ),
    )
    val dmMatGraphAddHeightToNormal: MethodHandle = downcall(
        "dm_mat_graph_add_height_to_normal",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT),
    )
    val dmMatGraphSetOutputs: MethodHandle = downcall(
        "dm_mat_graph_set_outputs",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
            ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
        ),
    )

    // --- Photoshop / Substance Painter Multi-Layer PBR Material Stack & Baker ---
    val dmMatStackCreate: MethodHandle = downcall(
        "dm_mat_stack_create",
        FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT),
    )
    val dmMatStackDestroy: MethodHandle = downcall("dm_mat_stack_destroy", FunctionDescriptor.ofVoid(ValueLayout.ADDRESS))
    val dmMatStackBakeMeshMaps: MethodHandle = downcall(
        "dm_mat_stack_bake_mesh_maps",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
        ),
    )
    val dmMatStackAddFillLayer: MethodHandle = downcall(
        "dm_mat_stack_add_fill_layer",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
        ),
    )
    val dmMatStackAddPaintLayer: MethodHandle = downcall(
        "dm_mat_stack_add_paint_layer",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS),
    )
    val dmMatStackAddProceduralLayerFromGraph: MethodHandle = downcall(
        "dm_mat_stack_add_procedural_layer_from_graph",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS),
    )
    val dmMatStackSetLayerProjection: MethodHandle = downcall(
        "dm_mat_stack_set_layer_projection",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT),
    )
    val dmMatStackSetChannelOverride: MethodHandle = downcall(
        "dm_mat_stack_set_channel_override",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT),
    )
    val dmMatStackUndo: MethodHandle = downcall(
        "dm_mat_stack_undo",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS),
    )
    val dmMatStackRedo: MethodHandle = downcall(
        "dm_mat_stack_redo",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS),
    )
    val dmMatStackSetColorFormat: MethodHandle = downcall(
        "dm_mat_stack_set_color_format",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT),
    )
    val dmMatStackRegisterCustomChannel: MethodHandle = downcall(
        "dm_mat_stack_register_custom_channel",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
        ),
    )
    val dmMatStackPackChannelU16: MethodHandle = downcall(
        "dm_mat_stack_pack_channel_u16",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT,
        ),
    )
    val dmMatStackPackChannelF16: MethodHandle = downcall(
        "dm_mat_stack_pack_channel_f16",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
            ValueLayout.ADDRESS, ValueLayout.JAVA_INT,
        ),
    )
    // --- First-Class Boolean Splits, Planar Cuts/Splits & Infinite-Line Ops ---
    val dmBooleanSplit: MethodHandle = downcall(
        "dm_boolean_split",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS),
    )
    val dmPlanarSplit: MethodHandle = downcall(
        "dm_planar_split",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
        ),
    )
    val dmLinePlanarSplit: MethodHandle = downcall(
        "dm_line_planar_split",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
        ),
    )
    val dmMeshInfiniteLineIntersect: MethodHandle = downcall(
        "dm_mesh_infinite_line_intersect",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.ADDRESS, ValueLayout.JAVA_INT,
        ),
    )
    val dmMatStackEvaluateDirty: MethodHandle = downcall(
        "dm_mat_stack_evaluate_dirty",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS),
    )
    val dmMatStackChannelPtr: MethodHandle = downcall(
        "dm_mat_stack_channel_ptr",
        FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS),
    )

    val dmSkeletonComputeHeatWeights: MethodHandle = downcall(
        "dm_skeleton_compute_heat_weights",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT),
    )
    val dmMatStackPaint3dBoxProjection: MethodHandle = downcall(
        "dm_mat_stack_paint_3d_box_projection",
        FunctionDescriptor.of(
            ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
        ),
    )

    // --- Complete Selection & Topological Traversal Engine ---
    val dmSelectConvert: MethodHandle = downcall(
        "dm_select_convert",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT),
    )
    val dmSelectRegionBoundaryLoop: MethodHandle = downcall(
        "dm_select_region_boundary_loop",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG),
    )
    val dmSelectLoopInnerRegion: MethodHandle = downcall(
        "dm_select_loop_inner_region",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT),
    )
    val dmSelectEdgeChain: MethodHandle = downcall(
        "dm_select_edge_chain",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT),
    )
    val dmSelectEdgeLoop: MethodHandle = downcall(
        "dm_select_edge_loop",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT),
    )
    val dmSelectEdgeRingNth: MethodHandle = downcall(
        "dm_select_edge_ring_nth",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT),
    )
    val dmSelectFaceLoop: MethodHandle = downcall(
        "dm_select_face_loop",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT),
    )
    val dmSelectLinkedFlatFaces: MethodHandle = downcall(
        "dm_select_linked_flat_faces",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT),
    )
    val dmSelectLinkedDelimited: MethodHandle = downcall(
        "dm_select_linked_delimited",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT),
    )
    val dmSelectMore: MethodHandle = downcall(
        "dm_select_more",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT),
    )
    val dmSelectLess: MethodHandle = downcall(
        "dm_select_less",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT),
    )
    val dmSelectSimilar: MethodHandle = downcall(
        "dm_select_similar",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT),
    )
    val dmSelectByTrait: MethodHandle = downcall(
        "dm_select_by_trait",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT),
    )
    val dmSelectMirror: MethodHandle = downcall(
        "dm_select_mirror",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT),
    )
    val dmMeshGetSelectedIndices: MethodHandle = downcall(
        "dm_mesh_get_selected_indices",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT),
    )

    // --- Complete Blender 5.3 Menu Algorithm Suite ---
    val dmNormalsRecomputeFull: MethodHandle = downcall(
        "dm_normals_recompute_full",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG),
    )
    val dmNormalsWeighted: MethodHandle = downcall(
        "dm_normals_weighted",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT),
    )
    val dmNormalsSmooth: MethodHandle = downcall(
        "dm_normals_smooth",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT),
    )
    val dmNormalsSpherize: MethodHandle = downcall(
        "dm_normals_spherize",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT),
    )
    val dmShadeAutoSmooth: MethodHandle = downcall(
        "dm_shade_auto_smooth",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT),
    )
    val dmCleanMakePlanarFaces: MethodHandle = downcall(
        "dm_clean_make_planar_faces",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT),
    )
    val dmMeshSnapToSymmetry: MethodHandle = downcall(
        "dm_mesh_snap_to_symmetry",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT),
    )
    val dmMeshSetOrigin: MethodHandle = downcall(
        "dm_mesh_set_origin",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT),
    )
    val dmEdgeRotate: MethodHandle = downcall(
        "dm_edge_rotate",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT),
    )
    val dmFaceBeautifyFill: MethodHandle = downcall(
        "dm_face_beautify_fill",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT),
    )
    val dmSelectSideOfActive: MethodHandle = downcall(
        "dm_select_side_of_active",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT),
    )
    val dmSculptMaskSharpen: MethodHandle = downcall(
        "dm_sculpt_mask_sharpen",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT),
    )
    val dmSculptFaceSetFromMasked: MethodHandle = downcall(
        "dm_sculpt_face_set_from_masked",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT),
    )
    val dmUvRandomizeIslands: MethodHandle = downcall(
        "dm_uv_randomize_islands",
        FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT),
    )

    // --- Scene Interchange (GLB / USD / FBX), OpenEXR/PNG, NLA, Geometry Nodes, XPBD Cloth & Rigid Physics ---
    val dmBytesFree: MethodHandle = downcall(
        "dm_bytes_free",
        FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_LONG),
    )
    val dmIoExportGlbScene: MethodHandle = downcall(
        "dm_io_export_glb_scene",
        FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS),
    )
    val dmIoImportGlbScene: MethodHandle = downcall(
        "dm_io_import_glb_scene",
        FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS),
    )
    val dmGeoGraphCreate: MethodHandle = downcall("dm_geo_graph_create", FunctionDescriptor.of(ValueLayout.ADDRESS))
    val dmGeoGraphDestroy: MethodHandle = downcall("dm_geo_graph_destroy", FunctionDescriptor.ofVoid(ValueLayout.ADDRESS))
    val dmGeoGraphAddCube: MethodHandle = downcall("dm_geo_graph_add_cube", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT))
    val dmGeoGraphAddIcosphere: MethodHandle = downcall("dm_geo_graph_add_icosphere", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT))
    val dmGeoGraphAddDistributePoints: MethodHandle = downcall("dm_geo_graph_add_distribute_points", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT))
    val dmGeoGraphAddInstanceOnPoints: MethodHandle = downcall("dm_geo_graph_add_instance_on_points", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT))
    val dmGeoGraphSetOutput: MethodHandle = downcall("dm_geo_graph_set_output", FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_INT))
    val dmGeoGraphEvaluateIntoScene: MethodHandle = downcall("dm_geo_graph_evaluate_into_scene", FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS))
    val dmNlaCreate: MethodHandle = downcall("dm_nla_create", FunctionDescriptor.of(ValueLayout.ADDRESS))
    val dmNlaDestroy: MethodHandle = downcall("dm_nla_destroy", FunctionDescriptor.ofVoid(ValueLayout.ADDRESS))
    val dmNlaAddTrack: MethodHandle = downcall("dm_nla_add_track", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS))
    val dmNlaAddFCurveStrip: MethodHandle = downcall("dm_nla_add_fcurve_strip", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT))
    val dmNlaEvaluateScalar: MethodHandle = downcall("dm_nla_evaluate_scalar", FunctionDescriptor.of(ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.ADDRESS))
    val dmClothCreate: MethodHandle = downcall("dm_cloth_create", FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT))
    val dmClothDestroy: MethodHandle = downcall("dm_cloth_destroy", FunctionDescriptor.ofVoid(ValueLayout.ADDRESS))
    val dmClothStep: MethodHandle = downcall("dm_cloth_step", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT))
    val dmRigidWorldCreate: MethodHandle = downcall("dm_rigid_world_create", FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT))
    val dmRigidWorldDestroy: MethodHandle = downcall("dm_rigid_world_destroy", FunctionDescriptor.ofVoid(ValueLayout.ADDRESS))
    val dmRigidWorldAddSphere: MethodHandle = downcall("dm_rigid_world_add_sphere", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT))
    val dmRigidWorldStep: MethodHandle = downcall("dm_rigid_world_step", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT))
    val dmRigidWorldGetPose: MethodHandle = downcall("dm_rigid_world_get_pose", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS))
    val dmMeshCreateUvSphere: MethodHandle = downcall("dm_mesh_create_uv_sphere", FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT))
    val dmMeshCreateCylinder: MethodHandle = downcall("dm_mesh_create_cylinder", FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT))
    val dmMeshCreateCone: MethodHandle = downcall("dm_mesh_create_cone", FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT))
    val dmMeshCreateCapsule: MethodHandle = downcall("dm_mesh_create_capsule", FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT))
    val dmMeshCreateBezierTube: MethodHandle = downcall("dm_mesh_create_bezier_tube", FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT))
    val dmMeshCreateMetaballs: MethodHandle = downcall("dm_mesh_create_metaballs", FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT))
    val dmMeshDual: MethodHandle = downcall("dm_mesh_dual", FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG))
    val dmMeshTransferData: MethodHandle = downcall("dm_mesh_transfer_data", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT))
    val dmMeshApplyTransform: MethodHandle = downcall("dm_mesh_apply_transform", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG))
    val dmClothSetSelfCollision: MethodHandle = downcall("dm_cloth_set_self_collision", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT))
    val dmIoExportFbxBinary: MethodHandle = downcall("dm_io_export_fbx_binary", FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS))
    val dmIoImportFbxAuto: MethodHandle = downcall("dm_io_import_fbx_auto", FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS))
    val dmHairScatterOnMesh: MethodHandle = downcall("dm_hair_scatter_on_mesh", FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT))
    val dmHairDestroy: MethodHandle = downcall("dm_hair_destroy", FunctionDescriptor.ofVoid(ValueLayout.ADDRESS))
    val dmHairGroomBrush: MethodHandle = downcall("dm_hair_groom_brush", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT))
    val dmHairStepPhysics: MethodHandle = downcall("dm_hair_step_physics", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT))
    val dmHairToRibbonMesh: MethodHandle = downcall("dm_hair_to_ribbon_mesh", FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT))
    val dmSmokeCreate: MethodHandle = downcall("dm_smoke_create", FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT))
    val dmSmokeDestroy: MethodHandle = downcall("dm_smoke_destroy", FunctionDescriptor.ofVoid(ValueLayout.ADDRESS))
    val dmSmokeAddEmitter: MethodHandle = downcall("dm_smoke_add_emitter", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT))
    val dmSmokeStep: MethodHandle = downcall("dm_smoke_step", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT))
    val dmSmokeExtractMesh: MethodHandle = downcall("dm_smoke_extract_mesh", FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT))
    val dmGpCreate: MethodHandle = downcall("dm_gp_create", FunctionDescriptor.of(ValueLayout.ADDRESS))
    val dmGpDestroy: MethodHandle = downcall("dm_gp_destroy", FunctionDescriptor.ofVoid(ValueLayout.ADDRESS))
    val dmGpAddStroke: MethodHandle = downcall("dm_gp_add_stroke", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT))
    val dmGpToRenderMesh: MethodHandle = downcall("dm_gp_to_render_mesh", FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT))

    // --- Frontend Viewport Engine (Multi-Object Raycast, Zero-Copy Edit Overlay, Gizmo Drag, Box/Circle/Lasso Pick) ---
    val dmSceneMeshCount: MethodHandle = downcall("dm_scene_mesh_count", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS))
    val dmSceneMeshIds: MethodHandle = downcall("dm_scene_mesh_ids", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT))
    val dmSceneDuplicateMesh: MethodHandle = downcall("dm_scene_duplicate_mesh", FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG))
    val dmMeshSetTransform: MethodHandle = downcall("dm_mesh_set_transform", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS))
    val dmMeshGetTransform: MethodHandle = downcall("dm_mesh_get_transform", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS))
    val dmMeshSetVisible: MethodHandle = downcall("dm_mesh_set_visible", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT))
    val dmSceneRaycast: MethodHandle = downcall("dm_scene_raycast", FunctionDescriptor.of(SCENE_RAY_HIT_LAYOUT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT))
    val dmMeshSyncEditOverlay: MethodHandle = downcall("dm_mesh_sync_edit_overlay", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS))
    val dmEditBeginTransform: MethodHandle = downcall("dm_edit_begin_transform", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG))
    val dmEditUpdateTransform: MethodHandle = downcall("dm_edit_update_transform", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS))
    val dmEditEndTransform: MethodHandle = downcall("dm_edit_end_transform", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG))
    val dmEditCancelTransform: MethodHandle = downcall("dm_edit_cancel_transform", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG))
    val dmSelectBoxNdc: MethodHandle = downcall("dm_select_box_ndc", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT))
    val dmSelectCircleNdc: MethodHandle = downcall("dm_select_circle_ndc", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT))
    val dmSelectLassoNdc: MethodHandle = downcall("dm_select_lasso_ndc", FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT))

    override fun close() {
        arena.close()
    }

    companion object {
        const val MOONSHINE_VERTEX_BYTES: Long = 48L

        val BRUSH_PARAMS_LAYOUT: StructLayout = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("kind"),
            ValueLayout.JAVA_INT.withName("falloff"),
            ValueLayout.JAVA_FLOAT.withName("radius"),
            ValueLayout.JAVA_FLOAT.withName("strength"),
            ValueLayout.JAVA_FLOAT.withName("secondary"),
            ValueLayout.JAVA_INT.withName("invert"),
            ValueLayout.JAVA_INT.withName("symmetry"),
            ValueLayout.JAVA_INT.withName("radial_x"),
            ValueLayout.JAVA_INT.withName("radial_y"),
            ValueLayout.JAVA_INT.withName("radial_z"),
        )

        val DAB_RESULT_LAYOUT: StructLayout = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("touched_leaves"),
            ValueLayout.JAVA_INT.withName("modified_vertices"),
        )

        val EDIT_RESULT_LAYOUT: StructLayout = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("vert_count"),
            ValueLayout.JAVA_INT.withName("edge_count"),
            ValueLayout.JAVA_INT.withName("face_count"),
            ValueLayout.JAVA_INT.withName("tri_count"),
        )

        val RAY_HIT_LAYOUT: StructLayout = MemoryLayout.structLayout(
            ValueLayout.JAVA_FLOAT.withName("t"),
            ValueLayout.JAVA_FLOAT.withName("u"),
            ValueLayout.JAVA_FLOAT.withName("v"),
            ValueLayout.JAVA_INT.withName("tri_index"),
            ValueLayout.JAVA_INT.withName("face_index"),
            ValueLayout.JAVA_INT.withName("hit"),
            ValueLayout.JAVA_FLOAT.withName("pos_x"),
            ValueLayout.JAVA_FLOAT.withName("pos_y"),
            ValueLayout.JAVA_FLOAT.withName("pos_z"),
            ValueLayout.JAVA_FLOAT.withName("norm_x"),
            ValueLayout.JAVA_FLOAT.withName("norm_y"),
            ValueLayout.JAVA_FLOAT.withName("norm_z"),
        )

        val RENDER_VIEW_LAYOUT: StructLayout = MemoryLayout.structLayout(
            ValueLayout.ADDRESS.withName("px"),
            ValueLayout.ADDRESS.withName("py"),
            ValueLayout.ADDRESS.withName("pz"),
            ValueLayout.ADDRESS.withName("nx"),
            ValueLayout.ADDRESS.withName("ny"),
            ValueLayout.ADDRESS.withName("nz"),
            ValueLayout.ADDRESS.withName("tri_indices"),
            ValueLayout.ADDRESS.withName("moonshine_vertices"),
            ValueLayout.ADDRESS.withName("dirty_ranges"),
            ValueLayout.JAVA_INT.withName("vertex_count"),
            ValueLayout.JAVA_INT.withName("tri_count"),
            ValueLayout.JAVA_INT.withName("dirty_range_count"),
            ValueLayout.JAVA_INT.withName("_pad"),
            ValueLayout.JAVA_LONG.withName("geometry_generation"),
            ValueLayout.JAVA_LONG.withName("topology_generation"),
            ValueLayout.JAVA_LONG.withName("attribute_generation"),
        )

        val SCENE_RAY_HIT_LAYOUT: StructLayout = MemoryLayout.structLayout(
            ValueLayout.JAVA_LONG.withName("mesh_id"),
            RAY_HIT_LAYOUT.withName("hit"),
        )

        val EDIT_OVERLAY_VIEW_LAYOUT: StructLayout = MemoryLayout.structLayout(
            ValueLayout.ADDRESS.withName("edge_pairs"),
            ValueLayout.ADDRESS.withName("edge_flags"),
            ValueLayout.JAVA_INT.withName("edge_count"),
            ValueLayout.JAVA_INT.withName("_pad0"),
            ValueLayout.ADDRESS.withName("vert_select_words"),
            ValueLayout.JAVA_INT.withName("vert_select_word_count"),
            ValueLayout.JAVA_INT.withName("face_select_word_count"),
            ValueLayout.ADDRESS.withName("face_select_words"),
            ValueLayout.ADDRESS.withName("uv0_xy"),
            ValueLayout.ADDRESS.withName("color0_rgba"),
            ValueLayout.ADDRESS.withName("sculpt_mask"),
            ValueLayout.ADDRESS.withName("face_set"),
            ValueLayout.JAVA_INT.withName("vertex_count"),
            ValueLayout.JAVA_INT.withName("face_count"),
        )
    }
}
