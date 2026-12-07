@file:OptIn(kotlinx.cinterop.ExperimentalForeignApi::class)

package dittomesh

import dittomesh.cinterop.*
import kotlinx.cinterop.*

/**
 * First-class Kotlin Native wrapper over `dittomesh.h` (`cinterop`).
 * Exposes direct CPointer views into native SoA buffers, 48-byte `moonshine` GPU vertices, and dirty ranges.
 */
class NativeDittoScene : AutoCloseable {
    private val scene: CPointer<DmScene> = dm_scene_create()
        ?: error("Failed to create dittomesh scene")

    fun abiVersion(): UInt = dm_abi_version()

    fun createCube(size: Float = 2f): ULong = dm_mesh_create_cube(scene, size)

    fun createSculptGrid(width: Float, depth: Float, cols: UInt, rows: UInt): ULong =
        dm_mesh_create_sculpt_grid(scene, width, depth, cols, rows)

    fun setMode(meshId: ULong, mode: UInt): Boolean = dm_mesh_set_mode(scene, meshId, mode) == 1

    fun sculptDab(
        meshId: ULong,
        cx: Float, cy: Float, cz: Float,
        nx: Float, ny: Float, nz: Float,
        kind: UInt = DM_BRUSH_DRAW,
        radius: Float = 0.25f,
        strength: Float = 0.05f,
        symmetry: UInt = DM_SYM_NONE,
    ): Pair<UInt, UInt> = memScoped {
        val params = alloc<DmBrushParams>().apply {
            this.kind = kind
            this.falloff = DM_FALLOFF_SMOOTH
            this.radius = radius
            this.strength = strength
            this.secondary = 0.5f
            this.invert = 0u
            this.symmetry = symmetry
            this.radial_x = 1u
            this.radial_y = 1u
            this.radial_z = 1u
        }
        val res = dm_sculpt_dab(scene, meshId, cx, cy, cz, nx, ny, nz, params.ptr)
        res.useContents { touched_leaves to modified_vertices }
    }

    fun voxelRemesh(meshId: ULong, voxelSize: Float, smoothIterations: UInt = 2u): UInt =
        dm_mesh_voxel_remesh(scene, meshId, voxelSize, smoothIterations).useContents { face_count }

    fun decimateQem(meshId: ULong, targetRatio: Float, preserveBoundaries: Boolean = true): UInt =
        dm_mesh_decimate_qem(scene, meshId, targetRatio, if (preserveBoundaries) 1u else 0u).useContents { tri_count }

    fun multiresAddLevel(meshId: ULong): UInt = dm_multires_add_level(scene, meshId)
    fun multiresSwitchLevel(meshId: ULong, level: UInt): Boolean = dm_multires_switch_level(scene, meshId, level) == 1

    fun undo(meshId: ULong): Boolean = dm_mesh_undo(scene, meshId) == 1
    fun redo(meshId: ULong): Boolean = dm_mesh_redo(scene, meshId) == 1

    override fun close() {
        dm_scene_destroy(scene)
    }
}
