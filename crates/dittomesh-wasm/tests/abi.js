// d8 tests/abi.js -- <release wasm> <dittomesh-ffi/src/lib.rs>
const module = new WebAssembly.Module(readbuffer(arguments[0]));
const api = new WebAssembly.Instance(module).exports;
function check(value, message) { if (!value) throw Error(message); }
const symbols = [...read(arguments[1]).matchAll(/extern "C" fn (dm_\w+)\(/g)];
for (const [,name] of symbols) check(typeof api[name] === "function",name);
const ptr = api.dm_wasm_alloc(80), scene = api.dm_scene_create();
try {
    check(ptr && ptr % 16 === 0, "alignment");
    const mesh = api.dm_mesh_create_cube(scene, 1);
    check(mesh !== 0n && api.dm_scene_mesh_count(scene) === 1, "cube");
    check(api.dm_mesh_sync_render_view(scene,mesh,ptr), "render view");
    const view = new DataView(api.memory.buffer, ptr, 80);
    check(view.getUint32(40,true) === 12, "cube triangle count");
    check(api.dm_mesh_sync_edit_overlay(scene,mesh,ptr), "edit overlay");
    check(view.getUint32(8,true) > 0, "edge count");
    // Wasm32 passes a C struct return address before the ordinary arguments.
    api.dm_mesh_raycast(ptr,scene,mesh,0,0,2,0,0,-1,8);
    check(view.getUint32(20,true)===1, "ray hit");
    api.dm_edit_subdivide_catmull_clark(ptr,scene,mesh,1);
    check(view.getUint32(12,true)>12, "subdivide");
    check(api.dm_sculpt_mask_invert(scene,mesh), "sculpt mask");
    check(api.dm_uv_smart_project(scene,mesh,1.1,.01)>0, "UV projection");
    const stack=api.dm_mat_stack_create(32,32);
    try {
        api.dm_mat_stack_add_fill_layer(stack,1,1,1,1,0,.5,0);
        const layer=api.dm_mat_stack_add_paint_layer(stack);
        check(api.dm_mat_stack_paint_3d_dab(stack,scene,mesh,layer,0,0,.5,1,1,0,0,1,0,.5,0,1,1,0,0)>0,"paint dab");
    } finally { api.dm_mat_stack_destroy(stack); }
    const skeleton=api.dm_skeleton_create();
    try {
        check(api.dm_skeleton_add_bone(skeleton,-1,0,0,0,0,1,0,0)===0,"skeleton bone");
    } finally { api.dm_skeleton_destroy(skeleton); }
    check(api.dm_scene_remove_mesh(scene,mesh), "remove");
    check(api.dm_scene_mesh_count(scene) === 0, "empty scene");
    const preview = api.dm_mesh_create_quad_sphere(scene, 1.15, 16);
    check(preview !== 0n && api.dm_mesh_sync_surface_render_view(scene, preview, ptr), "material preview surface");
    const memory = new DataView(api.memory.buffer);
    const vertices = memory.getUint32(ptr, true);
    const indices = memory.getUint32(ptr + 4, true);
    const triangles = memory.getUint32(ptr + 16, true);
    check(triangles === 3072, "material preview triangle count");
    let orientation = 0;
    for (let face = 0; face < triangles; face++) {
        const uv = [];
        for (let corner = 0; corner < 3; corner++) {
            const index = memory.getUint32(indices + 4 * (3 * face + corner), true);
            const offset = vertices + 48 * index + 24;
            uv.push([memory.getFloat32(offset, true), memory.getFloat32(offset + 4, true)]);
        }
        const [a, b, c] = uv;
        const area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
        orientation ||= Math.sign(area);
        check(Math.abs(area) > 0 && Math.sign(area) === orientation, "degenerate or flipped material preview UV");
    }
    print(symbols.length + " C ABI entry points verified");
} finally {
    api.dm_wasm_free(ptr,80);
    api.dm_scene_destroy(scene);
}
