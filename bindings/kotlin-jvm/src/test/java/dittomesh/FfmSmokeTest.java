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
            sceneDestroy.invokeExact(scene);

            System.out.printf("JAVA 21 FFM ZERO-COPY OK: verts=%d tris=%d mod=%d dirtyRanges=%d maxY=%.4f%n",
                vCount, tCount, modVerts, dirtyCount, maxY);
        }
    }
}
