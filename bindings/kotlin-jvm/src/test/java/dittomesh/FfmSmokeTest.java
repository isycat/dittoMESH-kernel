package dittomesh;

import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.nio.file.Path;

/**
 * End-to-end Java 21+ FFM zero-copy verification against compiled `dittomesh.dll` / `libdittomesh.so`.
 */
public final class FfmSmokeTest {
    public static void main(String[] args) throws Throwable {
        if (args.length < 1) {
            throw new IllegalArgumentException("Pass path to dittomesh shared library");
        }
        Path libPath = Path.of(args[0]).toAbsolutePath();

        StructLayout brushLayout = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("kind"),
            ValueLayout.JAVA_INT.withName("falloff"),
            ValueLayout.JAVA_FLOAT.withName("radius"),
            ValueLayout.JAVA_FLOAT.withName("strength"),
            ValueLayout.JAVA_FLOAT.withName("secondary"),
            ValueLayout.JAVA_INT.withName("invert"),
            ValueLayout.JAVA_INT.withName("symmetry"),
            ValueLayout.JAVA_INT.withName("radial_x"),
            ValueLayout.JAVA_INT.withName("radial_y"),
            ValueLayout.JAVA_INT.withName("radial_z")
        );
        StructLayout dabResultLayout = MemoryLayout.structLayout(
            ValueLayout.JAVA_INT.withName("touched_leaves"),
            ValueLayout.JAVA_INT.withName("modified_vertices")
        );
        StructLayout renderViewLayout = MemoryLayout.structLayout(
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
            ValueLayout.JAVA_LONG.withName("attribute_generation")
        );

        try (Arena arena = Arena.ofConfined()) {
            Linker linker = Linker.nativeLinker();
            SymbolLookup lib = SymbolLookup.libraryLookup(libPath, arena);

            MethodHandle abiVer = linker.downcallHandle(lib.find("dm_abi_version").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT));
            MethodHandle zigVer = linker.downcallHandle(lib.find("dm_zig_version").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT));
            MethodHandle sceneCreate = linker.downcallHandle(lib.find("dm_scene_create").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.ADDRESS));
            MethodHandle sceneDestroy = linker.downcallHandle(lib.find("dm_scene_destroy").orElseThrow(),
                FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
            MethodHandle createGrid = linker.downcallHandle(lib.find("dm_mesh_create_sculpt_grid").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT));
            MethodHandle setMode = linker.downcallHandle(lib.find("dm_mesh_set_mode").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT));
            MethodHandle syncView = linker.downcallHandle(lib.find("dm_mesh_sync_render_view").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
            MethodHandle clearDirty = linker.downcallHandle(lib.find("dm_mesh_clear_gpu_dirty_ranges").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
            MethodHandle beginStroke = linker.downcallHandle(lib.find("dm_sculpt_begin_stroke").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT));
            MethodHandle sculptDab = linker.downcallHandle(lib.find("dm_sculpt_dab").orElseThrow(),
                FunctionDescriptor.of(dabResultLayout, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
                    ValueLayout.ADDRESS));
            MethodHandle endStroke = linker.downcallHandle(lib.find("dm_sculpt_end_stroke").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
            MethodHandle undo = linker.downcallHandle(lib.find("dm_mesh_undo").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));

            int abi = (int) abiVer.invokeExact();
            int zig = (int) zigVer.invokeExact();
            if (abi != 1 || zig != 1) throw new AssertionError("Unexpected ABI/Zig versions: " + abi + "/" + zig);

            MemorySegment scene = (MemorySegment) sceneCreate.invokeExact();
            long meshId = (long) createGrid.invokeExact(scene, 4.0f, 4.0f, 64, 64);
            int modeOk = (int) setMode.invokeExact(scene, meshId, 2);
            if (modeOk != 1) throw new AssertionError("setMode failed");

            MemorySegment view = arena.allocate(renderViewLayout);
            int ok = (int) syncView.invokeExact(scene, meshId, view);
            if (ok != 1) throw new AssertionError("syncView failed");
            int vCount = view.get(ValueLayout.JAVA_INT, 72);
            int tCount = view.get(ValueLayout.JAVA_INT, 76);
            if (vCount != 65 * 65 || tCount != 64 * 64 * 2) {
                throw new AssertionError("Unexpected counts: " + vCount + ", " + tCount);
            }
            int cleared = (int) clearDirty.invokeExact(scene, meshId);
            if (cleared != 1) throw new AssertionError("clearDirty failed");

            MemorySegment brush = arena.allocate(brushLayout);
            brush.set(ValueLayout.JAVA_INT, 0, 0); // Draw
            brush.set(ValueLayout.JAVA_INT, 4, 0); // Smooth falloff
            brush.set(ValueLayout.JAVA_FLOAT, 8, 0.5f); // radius
            brush.set(ValueLayout.JAVA_FLOAT, 12, 0.25f); // strength
            brush.set(ValueLayout.JAVA_FLOAT, 16, 0.5f);
            brush.set(ValueLayout.JAVA_INT, 20, 0);
            brush.set(ValueLayout.JAVA_INT, 24, 0);
            brush.set(ValueLayout.JAVA_INT, 28, 1);
            brush.set(ValueLayout.JAVA_INT, 32, 1);
            brush.set(ValueLayout.JAVA_INT, 36, 1);

            int bs = (int) beginStroke.invokeExact(scene, meshId, 0, 0.0f, 0.0f, 0.0f);
            if (bs != 1) throw new AssertionError("beginStroke failed");
            MemorySegment dabRes = (MemorySegment) sculptDab.invokeExact(
                (SegmentAllocator) arena, scene, meshId, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, brush);
            int modVerts = dabRes.get(ValueLayout.JAVA_INT, 4);
            int es = (int) endStroke.invokeExact(scene, meshId);
            if (es != 1 || modVerts < 50) throw new AssertionError("Expected >50 modified verts, got " + modVerts);

            ok = (int) syncView.invokeExact(scene, meshId, view);
            if (ok != 1) throw new AssertionError("syncView after sculpt failed");
            int dirtyCount = view.get(ValueLayout.JAVA_INT, 80);
            MemorySegment mvSeg = view.get(ValueLayout.ADDRESS, 56).reinterpret((long) vCount * 48L);
            MemorySegment dirtySeg = view.get(ValueLayout.ADDRESS, 64).reinterpret((long) dirtyCount * 8L);

            // Read sculpted Y directly from zero-copy 48-byte Moonshine vertex buffer!
            float maxY = 0.0f;
            for (int r = 0; r < dirtyCount; r++) {
                int start = dirtySeg.get(ValueLayout.JAVA_INT, r * 8L);
                int count = dirtySeg.get(ValueLayout.JAVA_INT, r * 8L + 4L);
                for (int i = 0; i < count; i++) {
                    float y = mvSeg.get(ValueLayout.JAVA_FLOAT, (long) (start + i) * 48L + 4L);
                    if (y > maxY) maxY = y;
                }
            }
            if (maxY < 0.2f) throw new AssertionError("Expected zero-copy sculpted Y > 0.2, got " + maxY);

            int undone = (int) undo.invokeExact(scene, meshId);
            if (undone != 1) throw new AssertionError("undo failed");

            // Verify Skeleton + MaterialGraph + MaterialStack over Java 21 FFM!
            MethodHandle skelCreate = linker.downcallHandle(lib.find("dm_skeleton_create").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.ADDRESS));
            MethodHandle skelDestroy = linker.downcallHandle(lib.find("dm_skeleton_destroy").orElseThrow(),
                FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
            MethodHandle skelAddBone = linker.downcallHandle(lib.find("dm_skeleton_add_bone").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_SHORT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT));
            MethodHandle skelEnv = linker.downcallHandle(lib.find("dm_skeleton_compute_envelope_weights").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
            MethodHandle skelHeat = linker.downcallHandle(lib.find("dm_skeleton_compute_heat_weights").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT));
            MethodHandle skelSkin = linker.downcallHandle(lib.find("dm_skeleton_evaluate_and_skin").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT));

            MemorySegment skel = (MemorySegment) skelCreate.invokeExact();
            short b0 = (short) skelAddBone.invokeExact(skel, -1, 0f, 0f, 0f, 0f, 1f, 0f, 0f);
            short b1 = (short) skelAddBone.invokeExact(skel, (int) b0, 0f, 1f, 0f, 0f, 2f, 0f, 0f);
            if (b0 != 0 || b1 != 1) throw new AssertionError("skeleton bone ids mismatch");
            if ((int) skelEnv.invokeExact(skel, scene, meshId) != 1) throw new AssertionError("envelope weights failed");
            if ((int) skelHeat.invokeExact(skel, scene, meshId, 6) != 1) throw new AssertionError("heat weights failed");
            if ((int) skelSkin.invokeExact(skel, scene, meshId, 1) != 1) throw new AssertionError("skeleton DQS skin failed");
            skelDestroy.invokeExact(skel);

            MethodHandle mgCreate = linker.downcallHandle(lib.find("dm_mat_graph_create").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.ADDRESS));
            MethodHandle mgDestroy = linker.downcallHandle(lib.find("dm_mat_graph_destroy").orElseThrow(),
                FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
            MethodHandle mgPerlin = linker.downcallHandle(lib.find("dm_mat_graph_add_perlin").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT));
            MethodHandle mgOut = linker.downcallHandle(lib.find("dm_mat_graph_set_outputs").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT));
            MethodHandle msCreate = linker.downcallHandle(lib.find("dm_mat_stack_create").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT));
            MethodHandle msDestroy = linker.downcallHandle(lib.find("dm_mat_stack_destroy").orElseThrow(),
                FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
            MethodHandle msAddGraph = linker.downcallHandle(lib.find("dm_mat_stack_add_procedural_layer_from_graph").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
            MethodHandle msEval = linker.downcallHandle(lib.find("dm_mat_stack_evaluate_dirty").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS));

            MemorySegment mg = (MemorySegment) mgCreate.invokeExact();
            int nPerlin = (int) mgPerlin.invokeExact(mg, 4, 42);
            if ((int) mgOut.invokeExact(mg, nPerlin, -1, -1, nPerlin, -1, -1, -1) != 1) throw new AssertionError("mat_graph set_outputs failed");
            MemorySegment ms = (MemorySegment) msCreate.invokeExact(32, 32);
            int gl = (int) msAddGraph.invokeExact(ms, mg);
            if (gl <= 0) throw new AssertionError("mat_stack add_procedural_layer_from_graph failed");
            MethodHandle msRegCustom = linker.downcallHandle(lib.find("dm_mat_stack_register_custom_channel").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT));
            MethodHandle msPackF16 = linker.downcallHandle(lib.find("dm_mat_stack_pack_channel_f16").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS, ValueLayout.JAVA_INT));
            MemorySegment cName = arena.allocateUtf8String("subsurface");
            if ((int) msRegCustom.invokeExact(ms, cName, 2.5f, 0.1f, 0.0f, 1.0f, 3, 2, 1) != 1)
                throw new AssertionError("register_custom_channel failed");
            if ((int) msEval.invokeExact(ms) != 1) throw new AssertionError("mat_stack evaluate_dirty failed");
            MemorySegment f16Out = arena.allocate(32L * 32L * 4L * 2L);
            int packed = (int) msPackF16.invokeExact(ms, 0, cName, f16Out, 32 * 32 * 4);
            if (packed != 32 * 32 * 4) throw new AssertionError("pack_channel_f16 count mismatch: " + packed);
            msDestroy.invokeExact(ms);
            mgDestroy.invokeExact(mg);

            MethodHandle planarSplit = linker.downcallHandle(lib.find("dm_planar_split").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
            MemorySegment outPos = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment outNeg = arena.allocate(ValueLayout.JAVA_LONG);
            if ((int) planarSplit.invokeExact(scene, meshId, 0f, 0f, 0f, 1f, 0f, 0f, 0, outPos, outNeg) != 1)
                throw new AssertionError("dm_planar_split failed");
            if (outPos.get(ValueLayout.JAVA_LONG, 0L) == 0L || outNeg.get(ValueLayout.JAVA_LONG, 0L) == 0L)
                throw new AssertionError("dm_planar_split returned invalid mesh IDs");

            MethodHandle selTrait = linker.downcallHandle(lib.find("dm_select_by_trait").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT));
            MethodHandle selConvert = linker.downcallHandle(lib.find("dm_select_convert").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT));
            int rim = (int) selTrait.invokeExact(scene, meshId, 1, 0.0f);
            if (rim != 64 * 4) throw new AssertionError("Expected 256 boundary rim edges, got " + rim);
            int rimVerts = (int) selConvert.invokeExact(scene, meshId, 1, 0, 1);
            if (rimVerts != 256) throw new AssertionError("Expected 256 rim verts, got " + rimVerts);

            // Verify GLB Roundtrip + Geometry Nodes + NLA + RigidBody Physics over Java 21 FFM!
            MethodHandle expGlb = linker.downcallHandle(lib.find("dm_io_export_glb_scene").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
            MethodHandle impGlb = linker.downcallHandle(lib.find("dm_io_import_glb_scene").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
            MethodHandle freeBytes = linker.downcallHandle(lib.find("dm_bytes_free").orElseThrow(),
                FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
            MemorySegment glbLen = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment glbPtr = (MemorySegment) expGlb.invokeExact(scene, meshId, MemorySegment.NULL, glbLen);
            long glbSize = glbLen.get(ValueLayout.JAVA_LONG, 0L);
            if (glbPtr.equals(MemorySegment.NULL) || glbSize < 128) throw new AssertionError("GLB export failed");
            long glbMesh = (long) impGlb.invokeExact(scene, glbPtr, glbSize, MemorySegment.NULL);
            freeBytes.invokeExact(glbPtr, glbSize);
            if (glbMesh == 0L) throw new AssertionError("GLB import failed");

            MethodHandle ggCreate = linker.downcallHandle(lib.find("dm_geo_graph_create").orElseThrow(), FunctionDescriptor.of(ValueLayout.ADDRESS));
            MethodHandle ggDestroy = linker.downcallHandle(lib.find("dm_geo_graph_destroy").orElseThrow(), FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
            MethodHandle ggSph = linker.downcallHandle(lib.find("dm_geo_graph_add_icosphere").orElseThrow(), FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT));
            MethodHandle ggSetOut = linker.downcallHandle(lib.find("dm_geo_graph_set_output").orElseThrow(), FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_INT));
            MethodHandle ggEval = linker.downcallHandle(lib.find("dm_geo_graph_evaluate_into_scene").orElseThrow(), FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
            MemorySegment gg = (MemorySegment) ggCreate.invokeExact();
            int gn = (int) ggSph.invokeExact(gg, 1.0f, 2);
            ggSetOut.invokeExact(gg, gn);
            long geoMesh = (long) ggEval.invokeExact(gg, scene);
            ggDestroy.invokeExact(gg);
            if (geoMesh == 0L) throw new AssertionError("GeoNodes eval failed");

            MethodHandle rwCreate = linker.downcallHandle(lib.find("dm_rigid_world_create").orElseThrow(), FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT));
            MethodHandle rwDestroy = linker.downcallHandle(lib.find("dm_rigid_world_destroy").orElseThrow(), FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
            MethodHandle rwAddSph = linker.downcallHandle(lib.find("dm_rigid_world_add_sphere").orElseThrow(), FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT));
            MethodHandle rwStep = linker.downcallHandle(lib.find("dm_rigid_world_step").orElseThrow(), FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT));
            MethodHandle rwPose = linker.downcallHandle(lib.find("dm_rigid_world_get_pose").orElseThrow(), FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
            MemorySegment rw = (MemorySegment) rwCreate.invokeExact(-9.81f, 1, 0.0f);
            int rb = (int) rwAddSph.invokeExact(rw, 0f, 2.0f, 0f, 0.5f, 1.0f, 0.5f, 0.4f);
            if ((int) rwStep.invokeExact(rw, 0.1f, 4) != 1) throw new AssertionError("rigid step failed");
            MemorySegment pos3 = arena.allocate(12L);
            if ((int) rwPose.invokeExact(rw, rb, pos3, MemorySegment.NULL) != 1) throw new AssertionError("rigid get_pose failed");
            if (pos3.get(ValueLayout.JAVA_FLOAT, 4L) >= 2.0f) throw new AssertionError("rigid sphere did not fall");
            rwDestroy.invokeExact(rw);

            // Verify new Primitives + Dual Mesh + Cross-Topology Data Transfer over Java 21 FFM!
            MethodHandle mkCap = linker.downcallHandle(lib.find("dm_mesh_create_capsule").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT));
            MethodHandle mkDual = linker.downcallHandle(lib.find("dm_mesh_dual").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
            MethodHandle xfer = linker.downcallHandle(lib.find("dm_mesh_transfer_data").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT));
            long capId = (long) mkCap.invokeExact(scene, 0.5f, 1.0f, 12, 4);
            long dualId = (long) mkDual.invokeExact(scene, capId);
            if (capId == 0L || dualId == 0L) throw new AssertionError("capsule or dual_mesh failed");
            int xferCnt = (int) xfer.invokeExact(scene, capId, dualId, 0x3F, 0.0f);
            if (xferCnt <= 0) throw new AssertionError("data transfer returned 0");

            // Verify Binary FBX 7.4 + Hair Groom/XPBD + 3D Smoke Fluid + Grease Pencil v3 over Java 21 FFM!
            MethodHandle expFbxBin = linker.downcallHandle(lib.find("dm_io_export_fbx_binary").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
            MethodHandle impFbxAuto = linker.downcallHandle(lib.find("dm_io_import_fbx_auto").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
            MemorySegment fbxLen = arena.allocate(ValueLayout.JAVA_LONG);
            MemorySegment fbxPtr = (MemorySegment) expFbxBin.invokeExact(scene, capId, MemorySegment.NULL, fbxLen);
            long fbxSize = fbxLen.get(ValueLayout.JAVA_LONG, 0L);
            if (fbxPtr.equals(MemorySegment.NULL) || fbxSize < 64) throw new AssertionError("FBX binary export failed");
            long fbxMesh = (long) impFbxAuto.invokeExact(scene, fbxPtr, fbxSize, MemorySegment.NULL);
            freeBytes.invokeExact(fbxPtr, fbxSize);
            if (fbxMesh == 0L) throw new AssertionError("FBX binary import failed");

            MethodHandle hairScatter = linker.downcallHandle(lib.find("dm_hair_scatter_on_mesh").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT));
            MethodHandle hairStep = linker.downcallHandle(lib.find("dm_hair_step_physics").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT));
            MethodHandle hairRibbon = linker.downcallHandle(lib.find("dm_hair_to_ribbon_mesh").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT));
            MethodHandle hairDestroy = linker.downcallHandle(lib.find("dm_hair_destroy").orElseThrow(), FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
            MemorySegment hair = (MemorySegment) hairScatter.invokeExact(scene, capId, 24, 6, 0.4f, 0.01f, 0.002f, 7);
            if ((int) hairStep.invokeExact(hair, 0f, -9.81f, 0f, 1f, 0f, 0f, 0.3f, 0.05f, 0.016f, 2) != 1) throw new AssertionError("hair physics failed");
            long hairMesh = (long) hairRibbon.invokeExact(hair, scene, 0f, 0f, 5f);
            hairDestroy.invokeExact(hair);
            if (hairMesh == 0L) throw new AssertionError("hair ribbon mesh failed");

            MethodHandle smkCreate = linker.downcallHandle(lib.find("dm_smoke_create").orElseThrow(), FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT));
            MethodHandle smkEmit = linker.downcallHandle(lib.find("dm_smoke_add_emitter").orElseThrow(), FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT));
            MethodHandle smkStep = linker.downcallHandle(lib.find("dm_smoke_step").orElseThrow(), FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT));
            MethodHandle smkDestroy = linker.downcallHandle(lib.find("dm_smoke_destroy").orElseThrow(), FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
            MemorySegment smk = (MemorySegment) smkCreate.invokeExact(10, 10, 10);
            if ((int) smkEmit.invokeExact(smk, 0.5f, 0.3f, 0.5f, 0.2f, 2.0f, 3.0f, 0f, 0.5f, 0f) != 1) throw new AssertionError("smoke emit failed");
            if ((int) smkStep.invokeExact(smk, 0.05f, 8) != 1) throw new AssertionError("smoke step failed");
            smkDestroy.invokeExact(smk);

            MethodHandle gpCreate = linker.downcallHandle(lib.find("dm_gp_create").orElseThrow(), FunctionDescriptor.of(ValueLayout.ADDRESS));
            MethodHandle gpAdd = linker.downcallHandle(lib.find("dm_gp_add_stroke").orElseThrow(), FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT));
            MethodHandle gpMeshFn = linker.downcallHandle(lib.find("dm_gp_to_render_mesh").orElseThrow(), FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT));
            MethodHandle gpDestroy = linker.downcallHandle(lib.find("dm_gp_destroy").orElseThrow(), FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
            MemorySegment gp = (MemorySegment) gpCreate.invokeExact();
            MemorySegment pts = arena.allocateArray(ValueLayout.JAVA_FLOAT, new float[]{0f, 0f, 0f, 1f, 1f, 0.5f, 0f, 0.8f, 2f, 0f, 0f, 0.4f});
            if ((int) gpAdd.invokeExact(gp, 1, pts, 3, 0.05f, 0, 1f, 0.2f, 0.1f, 1f) != 1) throw new AssertionError("gp add stroke failed");
            long gpMesh = (long) gpMeshFn.invokeExact(gp, scene, 1, 0f, 0f, 5f);
            gpDestroy.invokeExact(gp);
            if (gpMesh == 0L) throw new AssertionError("gp render mesh failed");

            // Verify Frontend Viewport APIs over Java 21 FFM: Scene Raycast, Edit Overlay, Gizmo Drag Session & Box Select!
            StructLayout rayHitLayout = MemoryLayout.structLayout(
                ValueLayout.JAVA_FLOAT.withName("t"), ValueLayout.JAVA_FLOAT.withName("u"), ValueLayout.JAVA_FLOAT.withName("v"),
                ValueLayout.JAVA_INT.withName("tri_index"), ValueLayout.JAVA_INT.withName("face_index"), ValueLayout.JAVA_INT.withName("hit"),
                ValueLayout.JAVA_FLOAT.withName("pos_x"), ValueLayout.JAVA_FLOAT.withName("pos_y"), ValueLayout.JAVA_FLOAT.withName("pos_z"),
                ValueLayout.JAVA_FLOAT.withName("norm_x"), ValueLayout.JAVA_FLOAT.withName("norm_y"), ValueLayout.JAVA_FLOAT.withName("norm_z")
            );
            StructLayout sceneRayHitLayout = MemoryLayout.structLayout(
                ValueLayout.JAVA_LONG.withName("mesh_id"),
                rayHitLayout.withName("hit")
            );
            StructLayout editOverlayLayout = MemoryLayout.structLayout(
                ValueLayout.ADDRESS.withName("edge_pairs"), ValueLayout.ADDRESS.withName("edge_flags"),
                ValueLayout.JAVA_INT.withName("edge_count"), ValueLayout.JAVA_INT.withName("_pad0"),
                ValueLayout.ADDRESS.withName("vert_select_words"), ValueLayout.JAVA_INT.withName("vert_select_word_count"),
                ValueLayout.JAVA_INT.withName("face_select_word_count"), ValueLayout.ADDRESS.withName("face_select_words"),
                ValueLayout.ADDRESS.withName("uv0_xy"), ValueLayout.ADDRESS.withName("color0_rgba"),
                ValueLayout.ADDRESS.withName("sculpt_mask"), ValueLayout.ADDRESS.withName("face_set"),
                ValueLayout.JAVA_INT.withName("vertex_count"), ValueLayout.JAVA_INT.withName("face_count")
            );
            MethodHandle dupMesh = linker.downcallHandle(lib.find("dm_scene_duplicate_mesh").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
            MethodHandle setXform = linker.downcallHandle(lib.find("dm_mesh_set_transform").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
            MethodHandle sceneRay = linker.downcallHandle(lib.find("dm_scene_raycast").orElseThrow(),
                FunctionDescriptor.of(sceneRayHitLayout, ValueLayout.ADDRESS,
                    ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT));
            MethodHandle syncOverlay = linker.downcallHandle(lib.find("dm_mesh_sync_edit_overlay").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
            MethodHandle selBox = linker.downcallHandle(lib.find("dm_select_box_ndc").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT,
                    ValueLayout.JAVA_INT, ValueLayout.JAVA_INT));
            MethodHandle begTx = linker.downcallHandle(lib.find("dm_edit_begin_transform").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
            MethodHandle updTx = linker.downcallHandle(lib.find("dm_edit_update_transform").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
            MethodHandle endTx = linker.downcallHandle(lib.find("dm_edit_end_transform").orElseThrow(),
                FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));

            long dupId = (long) dupMesh.invokeExact(scene, capId);
            if (dupId == 0L) throw new AssertionError("duplicate_mesh failed");
            MemorySegment xform = arena.allocateArray(ValueLayout.JAVA_FLOAT, new float[]{
                1,0,0,0,  0,1,0,0,  0,0,1,0,  50f,0f,0f,1f
            });
            if ((int) setXform.invokeExact(scene, dupId, xform) != 1) throw new AssertionError("set_transform failed");
            MemorySegment sHit = (MemorySegment) sceneRay.invokeExact((SegmentAllocator) arena, scene, 50f, 0f, 5f, 0f, 0f, -1f, 20f);
            if (sHit.get(ValueLayout.JAVA_LONG, 0L) != dupId || sHit.get(ValueLayout.JAVA_INT, 8L + 20L) != 1)
                throw new AssertionError("scene_raycast did not hit translated duplicate");
            MemorySegment idMat = arena.allocateArray(ValueLayout.JAVA_FLOAT, new float[]{
                1,0,0,0,  0,1,0,0,  0,0,1,0,  0,0,0,1
            });
            int boxPicked = (int) selBox.invokeExact(scene, capId, idMat, 0, -1f, -1f, 1f, 1f, 0, 1);
            if (boxPicked <= 0) throw new AssertionError("select_box_ndc picked 0 verts");
            MemorySegment overlay = arena.allocate(editOverlayLayout);
            if ((int) syncOverlay.invokeExact(scene, capId, overlay) != 1) throw new AssertionError("sync_edit_overlay failed");
            if (overlay.get(ValueLayout.JAVA_INT, 16L) <= 0) throw new AssertionError("edit_overlay edge_count == 0");
            if ((int) begTx.invokeExact(scene, capId) <= 0) throw new AssertionError("edit_begin_transform failed");
            MemorySegment deltaTx = arena.allocateArray(ValueLayout.JAVA_FLOAT, new float[]{
                1,0,0,0,  0,1,0,0,  0,0,1,0,  0f,0.5f,0f,1f
            });
            if ((int) updTx.invokeExact(scene, capId, deltaTx) <= 0) throw new AssertionError("edit_update_transform failed");
            if ((int) endTx.invokeExact(scene, capId) != 1) throw new AssertionError("edit_end_transform failed");

            sceneDestroy.invokeExact(scene);

            System.out.printf("JAVA 21 FFM ZERO-COPY OK: verts=%d tris=%d mod=%d dirtyRanges=%d maxY=%.4f viewport(ray+overlay+gizmo+box=%d)=OK%n",
                vCount, tCount, modVerts, dirtyCount, maxY, boxPicked);
        }
    }
}
