//! Cross-platform Vulkan (Windows/Linux) + Metal (macOS/iOS) hardware 3D viewport renderer
//! for `dittomesh` and `ditto3D`, built on `wgpu` with zero OpenGL / LWJGL / GLFW dependencies.

mod bloom;
mod pipelines;
mod resources;
mod shaders;

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;
use std::sync::mpsc;

use dittomesh_core::Scene;
use dittomesh_core::hidden_backs::HiddenBacks;
use bloom::Bloom;
use pipelines::GpuPipelines;
use resources::{
    BackdropUniforms, COLOR_FORMAT, DefaultTextures, EmissiveUniforms, FrameTargets,
    GpuMeshBuffers, GpuTextureEntry, GridUniforms, MeshUniforms, OutlineCompUniforms,
    OverlayUniforms, READBACK_RING_LEN, ReadbackState,
};

/// Packs shading mode (`0..=5` in low 8 bits) and unsigned fixed-point live height displacement
/// scale (`round(scale * 10_000)` in bits `8..=23`, `0` = disabled) into `GpuFrameDesc::shading_mode`
/// without altering the C ABI layout of `GpuFrameDesc`.
pub fn pack_shading_and_displacement(shading_mode: i32, disp_scale: f32) -> i32 {
    let mode = shading_mode & 0xFF;
    let fixed = (disp_scale.max(0.0) * 10_000.0).round().min(65_535.0) as i32;
    mode | (fixed << 8)
}

#[inline]
fn unpack_shading_and_displacement(packed: i32) -> (i32, i32) {
    let mode = packed & 0xFF;
    let disp_fixed = (((packed as u32) >> 8) & 0xFFFF) as i32;
    (mode, disp_fixed)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuMaterialSlot {
    pub base_tex_key: u64,
    pub aorm_tex_key: u64,
    pub emissive_tex_key: u64,
    pub normal_tex_key: u64,
    pub openpbr_tex_key: u64,
    pub udim_cols: i32,
    pub udim_rows: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuMeshDraw {
    pub mesh_id: u64,
    pub selected: u32,
    pub opacity: f32,
    pub slots_ptr: *const GpuMaterialSlot,
    pub slot_count: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuFrameDesc {
    pub width: u32,
    pub height: u32,
    pub view_proj: [f32; 16],
    pub camera_pos: [f32; 3],
    pub camera_ortho: u32,
    pub camera_view_dir: [f32; 3],
    pub camera_distance: f32,
    pub camera_right: [f32; 3],
    pub grid_minor_step: f32,
    pub camera_up: [f32; 3],
    pub grid_fade_radius: f32,
    pub grid_half_size: [f32; 2],
    pub grid_center_xz: [f32; 2],
    pub shading_mode: i32,
    pub channel_solo: i32,
    pub show_grid: u32,
    pub bloom: u32,
    pub top_color: [f32; 4],
    pub bottom_color: [f32; 4],
    pub outline_color: [f32; 4],
    pub grid_line_color: [f32; 4],
    pub grid_axis_x_color: [f32; 4],
    pub grid_axis_z_color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpuOverlayDesc {
    /// Depth-tested colored line vertices: 7 floats per vertex `[x, y, z, r, g, b, a]`.
    pub depth_line_verts: *const f32,
    /// Always-on-top colored line vertices: 7 floats per vertex `[x, y, z, r, g, b, a]`.
    pub overlay_line_verts: *const f32,
    /// Depth-tested screen-space circular vertex billboards: 10 floats per vertex `[x, y, z, cx, cy, r, g, b, a, size]`.
    pub depth_point_verts: *const f32,
    /// Always-on-top screen-space circular vertex billboards: 10 floats per vertex.
    pub overlay_point_verts: *const f32,
    /// Depth-tested symmetry plane triangles: 12 floats per vertex `[x, y, z, nx, ny, nz, u, v, r, g, b, a]`.
    pub sym_plane_verts: *const f32,
    /// Depth-tested translucent overlay triangles (selected faces): 7 floats per vertex `[x, y, z, r, g, b, a]`.
    pub depth_tri_verts: *const f32,
    pub depth_line_vert_count: u32,
    pub overlay_line_vert_count: u32,
    pub depth_point_vert_count: u32,
    pub overlay_point_vert_count: u32,
    pub sym_plane_vert_count: u32,
    pub depth_tri_vert_count: u32,
}

impl Default for GpuOverlayDesc {
    fn default() -> Self {
        Self {
            depth_line_verts: std::ptr::null(),
            overlay_line_verts: std::ptr::null(),
            depth_point_verts: std::ptr::null(),
            overlay_point_verts: std::ptr::null(),
            sym_plane_verts: std::ptr::null(),
            depth_tri_verts: std::ptr::null(),
            depth_line_vert_count: 0,
            overlay_line_vert_count: 0,
            depth_point_vert_count: 0,
            overlay_point_vert_count: 0,
            sym_plane_vert_count: 0,
            depth_tri_vert_count: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuOverlayGenerations {
    pub depth_lines_gen: u64,
    pub overlay_lines_gen: u64,
    pub depth_points_gen: u64,
    pub overlay_points_gen: u64,
    pub sym_planes_gen: u64,
    pub depth_tris_gen: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuViewportStats {
    pub frames_submitted: u64,
    pub frames_read_back: u64,
    pub blocking_wait_count: u64,
    pub vbo_bytes_uploaded: u64,
    pub vbo_partial_uploads: u64,
    pub vbo_full_uploads: u64,
    pub ibo_uploads: u64,
    pub overlay_hash_bytes: u64,
    pub overlay_upload_bytes: u64,
    pub overlay_upload_count: u64,
    pub mesh_bg_creates: u64,
}

struct DynamicVertexBuffer {
    buf: Option<wgpu::Buffer>,
    cap_bytes: u64,
    last_len: usize,
    last_gen: u64,
    last_digest: u128,
    upload_count: u64,
}

impl DynamicVertexBuffer {
    fn new() -> Self {
        Self {
            buf: None,
            cap_bytes: 0,
            last_len: 0,
            last_gen: 0,
            last_digest: 0,
            upload_count: 0,
        }
    }

    /// Uploads vertex bytes into the resident GPU buffer. When `generation != 0` matches the
    /// previously uploaded `(generation, len)`, skips both CPU hashing and `write_buffer` in O(1).
    /// Returns `(hashed_bytes, uploaded_bytes, did_upload)`.
    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        bytes: &[u8],
        generation: u64,
    ) -> (u64, u64, bool) {
        if bytes.is_empty() {
            self.last_len = 0;
            self.last_gen = 0;
            return (0, 0, false);
        }
        if generation != 0 && self.buf.is_some() && self.last_len == bytes.len() && self.last_gen == generation {
            return (0, 0, false);
        }
        let (hashed_bytes, digest) = if generation == 0 {
            let d = content_digest_128(bytes);
            if self.buf.is_some() && self.last_len == bytes.len() && self.last_gen == 0 && self.last_digest == d {
                return (bytes.len() as u64, 0, false);
            }
            (bytes.len() as u64, d)
        } else {
            (0, 0)
        };
        let needed = bytes.len() as u64;
        if needed > self.cap_bytes || self.buf.is_none() {
            let cap = needed.next_power_of_two().max(4096);
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: cap,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.buf = Some(buf);
            self.cap_bytes = cap;
        }
        if let Some(ref buf) = self.buf {
            queue.write_buffer(buf, 0, bytes);
            self.last_len = bytes.len();
            self.last_gen = generation;
            self.last_digest = digest;
            self.upload_count += 1;
            return (hashed_bytes, needed, true);
        }
        (hashed_bytes, 0, false)
    }
}

struct TargetBindGroups {
    outline_comp_bg: wgpu::BindGroup,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct MeshBgKey {
    repeats: bool,
    base: (u64, u64),
    aorm: (u64, u64),
    emissive: (u64, u64),
    normal: (u64, u64),
    openpbr: (u64, u64),
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct EmissiveBgKey {
    repeats: bool,
    emissive: (u64, u64),
}

pub struct GpuViewport {
    device: wgpu::Device,
    queue: wgpu::Queue,
    backend_name: String,
    sample_count: u32,
    pipelines: GpuPipelines,
    defaults: DefaultTextures,
    targets: Option<FrameTargets>,
    target_bgs: Option<TargetBindGroups>,
    meshes: HashMap<u64, GpuMeshBuffers>,
    textures: HashMap<u64, GpuTextureEntry>,
    /// Textures that hold sRGB colour, whose smaller levels are averaged as light.
    colour_textures: HashSet<u64>,
    next_tex_alloc_gen: u64,

    backdrop_ubo: wgpu::Buffer,
    grid_ubo: wgpu::Buffer,
    outline_comp_ubo: wgpu::Buffer,
    overlay_depth_ubo: wgpu::Buffer,
    overlay_top_ubo: wgpu::Buffer,

    backdrop_bg: wgpu::BindGroup,
    grid_bg: wgpu::BindGroup,
    overlay_depth_bg: wgpu::BindGroup,
    overlay_top_bg: wgpu::BindGroup,

    mesh_ubos: Vec<wgpu::Buffer>,
    mesh_bgs: Vec<Option<(MeshBgKey, wgpu::BindGroup)>>,
    emissive_ubos: Vec<wgpu::Buffer>,
    emissive_bgs: Vec<Option<(EmissiveBgKey, wgpu::BindGroup)>>,
    mesh_bg_create_count: u64,

    depth_lines_vbo: DynamicVertexBuffer,
    overlay_lines_vbo: DynamicVertexBuffer,
    depth_points_vbo: DynamicVertexBuffer,
    overlay_points_vbo: DynamicVertexBuffer,
    sym_planes_vbo: DynamicVertexBuffer,
    depth_tris_vbo: DynamicVertexBuffer,
    overlay_gens: GpuOverlayGenerations,
    mip_upload_scratch: Vec<u32>,
    mip_rects_scratch: Vec<[u32; 4]>,
    /// Of each run: mesh, first index, number of indices, bind group, whether it is selected, and which of a pair of pipelines draws it.
    draw_batches_scratch: Vec<(u64, u32, u32, usize, bool, usize)>,
    emissive_batches_scratch: Vec<(u64, u32, u32, usize, usize)>,
    /// The material slots of the meshes that show only the fronts of their faces.
    hidden_backs: HashMap<u64, HiddenBacks>,
    stats: GpuViewportStats,
    next_frame_seq: u64,
    /// Goes up whenever vertex or index data of any mesh is uploaded or a mesh is dropped.
    geometry_epoch: u64,
    /// What the selection outline mask on the GPU was drawn from. A frame whose mask would be drawn
    /// from the same things keeps the texture and skips the pass. Empty when there is no usable mask.
    outline_mask_key: Vec<u64>,
    outline_mask_key_scratch: Vec<u64>,
    outline_mask_passes: u64,
    #[cfg(test)]
    defer_async_poll_for_test: bool,
}

impl GpuViewport {
    pub fn new() -> Result<Self, String> {
        static INIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
            ..Default::default()
        });

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .or_else(|| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
            }))
        })
        .ok_or_else(|| "No Vulkan or Metal GPU adapter available".to_string())?;

        let info = adapter.get_info();
        let backend_label = match info.backend {
            wgpu::Backend::Vulkan => "Vulkan",
            wgpu::Backend::Metal => "Metal",
            other => return Err(format!("Unsupported GPU backend: {other:?}")),
        };
        let backend_name = format!("{backend_label} ({})", info.name);

        let mut limits = wgpu::Limits::default().using_resolution(adapter.limits());
        // The default of 256 MiB is less than the vertices of a large sculpt.
        limits.max_buffer_size = adapter.limits().max_buffer_size;
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("dittomesh_gpu_device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("Failed to create wgpu device on {backend_name}: {e}"))?;
        device.on_uncaptured_error(Box::new(|err| {
            let report = format!("=== dittoMESH wgpu uncaptured error ===\n{err}\n\n");
            eprintln!("{report}");
            if let Some(home) = std::env::var_os("USERPROFILE")
                .filter(|v| !v.is_empty())
                .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()))
            {
                let base = std::path::PathBuf::from(home).join(".ditto3d");
                let crash_dir = base.join("crashes").join("ditto3d");
                let _ = std::fs::create_dir_all(&crash_dir);
                let _ = std::fs::write(crash_dir.join("last-rust-panic.txt"), &report);
                let log_dir = base.join("ditto3d").join("logs");
                let _ = std::fs::create_dir_all(&log_dir);
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(log_dir.join("crash.log"))
                {
                    use std::io::Write;
                    let _ = f.write_all(report.as_bytes());
                    let _ = f.flush();
                }
            }
        }));

        let sample_count = if info.device_type == wgpu::DeviceType::Cpu { 1 } else { 4 };
        let pipelines = GpuPipelines::new(&device, sample_count);
        let defaults = DefaultTextures::new(&device, &queue);

        let backdrop_ubo = create_uniform_buf(&device, "ubo_backdrop", std::mem::size_of::<BackdropUniforms>());
        let grid_ubo = create_uniform_buf(&device, "ubo_grid", std::mem::size_of::<GridUniforms>());
        let outline_comp_ubo = create_uniform_buf(&device, "ubo_outline_comp", std::mem::size_of::<OutlineCompUniforms>());
        let overlay_depth_ubo = create_uniform_buf(&device, "ubo_overlay_depth", std::mem::size_of::<OverlayUniforms>());
        let overlay_top_ubo = create_uniform_buf(&device, "ubo_overlay_top", std::mem::size_of::<OverlayUniforms>());

        let backdrop_bg = single_ubo_bg(&device, &pipelines.backdrop_bgl, &backdrop_ubo);
        let grid_bg = single_ubo_bg(&device, &pipelines.grid_bgl, &grid_ubo);
        let overlay_depth_bg = single_ubo_bg(&device, &pipelines.overlay_bgl, &overlay_depth_ubo);
        let overlay_top_bg = single_ubo_bg(&device, &pipelines.overlay_bgl, &overlay_top_ubo);

        Ok(Self {
            device,
            queue,
            backend_name,
            sample_count,
            pipelines,
            defaults,
            targets: None,
            target_bgs: None,
            meshes: HashMap::new(),
            textures: HashMap::new(),
            colour_textures: HashSet::new(),
            next_tex_alloc_gen: 1,
            backdrop_ubo,
            grid_ubo,
            outline_comp_ubo,
            overlay_depth_ubo,
            overlay_top_ubo,
            backdrop_bg,
            grid_bg,
            overlay_depth_bg,
            overlay_top_bg,
            mesh_ubos: Vec::new(),
            mesh_bgs: Vec::new(),
            emissive_ubos: Vec::new(),
            emissive_bgs: Vec::new(),
            mesh_bg_create_count: 0,
            depth_lines_vbo: DynamicVertexBuffer::new(),
            overlay_lines_vbo: DynamicVertexBuffer::new(),
            depth_points_vbo: DynamicVertexBuffer::new(),
            overlay_points_vbo: DynamicVertexBuffer::new(),
            sym_planes_vbo: DynamicVertexBuffer::new(),
            depth_tris_vbo: DynamicVertexBuffer::new(),
            overlay_gens: GpuOverlayGenerations::default(),
            mip_upload_scratch: Vec::new(),
            mip_rects_scratch: Vec::new(),
            draw_batches_scratch: Vec::new(),
            emissive_batches_scratch: Vec::new(),
            hidden_backs: HashMap::new(),
            stats: GpuViewportStats::default(),
            next_frame_seq: 1,
            geometry_epoch: 0,
            outline_mask_key: Vec::new(),
            outline_mask_key_scratch: Vec::new(),
            outline_mask_passes: 0,
            #[cfg(test)]
            defer_async_poll_for_test: false,
        })
    }

    pub fn set_overlay_generations(&mut self, gens: GpuOverlayGenerations) {
        self.overlay_gens = gens;
    }

    pub fn stats(&self) -> GpuViewportStats {
        let mut s = self.stats;
        s.mesh_bg_creates = self.mesh_bg_create_count;
        s
    }

    pub fn reset_stats(&mut self) {
        self.stats = GpuViewportStats::default();
        self.mesh_bg_create_count = 0;
    }

    #[cfg(test)]
    pub(crate) fn overlay_upload_count(&self) -> u64 {
        self.depth_lines_vbo.upload_count
            + self.overlay_lines_vbo.upload_count
            + self.depth_points_vbo.upload_count
            + self.overlay_points_vbo.upload_count
            + self.sym_planes_vbo.upload_count
            + self.depth_tris_vbo.upload_count
    }

    #[cfg(test)]
    pub(crate) fn mesh_bg_create_count(&self) -> u64 {
        self.mesh_bg_create_count
    }

    pub fn backend_name(&self) -> &str {
        &self.backend_name
    }

    pub fn sync_mesh(&mut self, scene: &mut Scene, mesh_id: u64) -> bool {
        scene.refresh_modifier_targets(mesh_id, false);
        let Some(mesh) = scene.get_mut(mesh_id) else {
            self.meshes.remove(&mesh_id);
            self.hidden_backs.remove(&mesh_id);
            return false;
        };
        let sync_stats = GpuMeshBuffers::sync_from_mesh(&mut self.meshes, &self.device, &self.queue, mesh_id, mesh);
        if self.hidden_backs.get(&mesh_id) != Some(&mesh.hidden_backs) {
            self.hidden_backs.insert(mesh_id, mesh.hidden_backs.clone());
            self.geometry_epoch += 1;
        }
        self.record_mesh_sync_stats(sync_stats);
        self.meshes.contains_key(&mesh_id)
    }

    fn record_mesh_sync_stats(&mut self, s: resources::GpuMeshSyncStats) {
        if s.vbo_bytes > 0 || s.ibo_bytes > 0 || s.partial_vbo_upload || s.full_vbo_upload || s.ibo_upload || s.patched {
            self.geometry_epoch += 1;
        }
        self.stats.vbo_bytes_uploaded += s.vbo_bytes;
        if s.partial_vbo_upload {
            self.stats.vbo_partial_uploads += 1;
        }
        if s.full_vbo_upload {
            self.stats.vbo_full_uploads += 1;
        }
        if s.ibo_upload {
            self.stats.ibo_uploads += 1;
        }
    }

    pub fn remove_mesh(&mut self, mesh_id: u64) {
        self.meshes.remove(&mesh_id);
        self.hidden_backs.remove(&mesh_id);
        self.geometry_epoch += 1;
    }

    /// Says that a texture holds sRGB colour and not plain numbers. Call it before the texture's first upload.
    pub fn mark_colour_texture(&mut self, tex_key: u64) {
        if self.colour_textures.insert(tex_key) {
            self.textures.remove(&tex_key);
        }
    }

    /// Uploads a full BGRA8 texture directly from little-endian `0xAARRGGBB` `u32` pixels (zero CPU swizzle).
    pub fn upload_texture_bgra(&mut self, tex_key: u64, width: u32, height: u32, pixels_argb: &[u32], revision: u64) -> bool {
        if tex_key == 0 || width == 0 || height == 0 || pixels_argb.len() < (width as usize) * (height as usize) {
            return false;
        }
        let needs_alloc = match self.textures.get(&tex_key) {
            Some(entry) if entry.width == width && entry.height == height => {
                if entry.revision == revision {
                    return true;
                }
                false
            }
            _ => true,
        };
        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let mip_levels = mip_level_count_for(width, height);
        if needs_alloc {
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("dittomesh_pbr_tex"),
                size: extent,
                mip_level_count: mip_levels,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: if self.colour_textures.contains(&tex_key) { COLOR_FORMAT.add_srgb_suffix() } else { COLOR_FORMAT },
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let alloc_gen = self.next_tex_alloc_gen;
            self.next_tex_alloc_gen = self.next_tex_alloc_gen.wrapping_add(1).max(1);
            self.textures.insert(
                tex_key,
                GpuTextureEntry {
                    texture,
                    view,
                    width,
                    height,
                    revision,
                    alloc_gen,
                    mip_levels_cpu: Vec::new(),
                    has_non_black_rgb: false,
                },
            );
        }
        let average = averaging(self.colour_textures.contains(&tex_key));
        if let Some(entry) = self.textures.get_mut(&tex_key) {
            let byte_len = (width as usize) * (height as usize) * 4;
            let raw = &bytemuck::cast_slice::<u32, u8>(pixels_argb)[..byte_len];
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &entry.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                raw,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: Some(height),
                },
                extent,
            );
            let expected_mips = (mip_levels as usize).saturating_sub(1);
            let can_reuse_mips = entry.mip_levels_cpu.len() == expected_mips;
            if !can_reuse_mips {
                entry.mip_levels_cpu.clear();
                entry.mip_levels_cpu.reserve(expected_mips);
            }
            let (mut pw, mut ph) = (width, height);
            let base_slice = &pixels_argb[..(width as usize) * (height as usize)];
            let (has_non_black_rgb, is_uniform) = scan_texture_flags(base_slice);
            let uniform_fill = base_slice.first().copied().unwrap_or(0);
            entry.has_non_black_rgb = has_non_black_rgb;
            for level in 1..mip_levels {
                let (nw, nh) = ((pw / 2).max(1), (ph / 2).max(1));
                let dst_idx = (level - 1) as usize;
                let needed = (nw as usize) * (nh as usize);
                if can_reuse_mips {
                    if entry.mip_levels_cpu[dst_idx].len() != needed {
                        entry.mip_levels_cpu[dst_idx].resize(needed, 0);
                    }
                    if is_uniform {
                        entry.mip_levels_cpu[dst_idx].fill(uniform_fill);
                    } else if level == 1 {
                        downsample_box_into_argb(base_slice, pw, ph, &mut entry.mip_levels_cpu[0], nw, nh, average);
                    } else {
                        let (head, tail) = entry.mip_levels_cpu.split_at_mut(dst_idx);
                        downsample_box_into_argb(&head[dst_idx - 1], pw, ph, &mut tail[0], nw, nh, average);
                    }
                } else if is_uniform {
                    entry.mip_levels_cpu.push(vec![uniform_fill; needed]);
                } else {
                    let src: &[u32] = if level == 1 {
                        base_slice
                    } else {
                        &entry.mip_levels_cpu[dst_idx - 1]
                    };
                    entry.mip_levels_cpu.push(downsample_box_argb(src, pw, ph, nw, nh, average));
                }
                self.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &entry.texture,
                        mip_level: level,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytemuck::cast_slice::<u32, u8>(&entry.mip_levels_cpu[dst_idx]),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(nw * 4),
                        rows_per_image: Some(nh),
                    },
                    wgpu::Extent3d { width: nw, height: nh, depth_or_array_layers: 1 },
                );
                pw = nw;
                ph = nh;
            }
            entry.revision = revision;
        }
        true
    }

    /// Uploads a sparse rectangular sub-region `(x, y, rw, rh)` into an existing resident BGRA8 texture,
    /// tightly packing sub-rows when `rw < full_width` so staging copies stay O(rw * rh).
    #[allow(clippy::too_many_arguments)]
    pub fn upload_texture_rect_bgra(
        &mut self,
        tex_key: u64,
        full_width: u32,
        full_height: u32,
        x: u32,
        y: u32,
        rw: u32,
        rh: u32,
        full_pixels_argb: &[u32],
        revision: u64,
    ) -> bool {
        self.upload_texture_rects_bgra(
            tex_key,
            full_width,
            full_height,
            &[[x, y, rw, rh]],
            full_pixels_argb,
            revision,
        )
    }

    /// Batched sparse sub-rect upload: tightly packs every dirty mip-0 `[x, y, rw, rh]` sub-rect
    /// (`bytes_per_row = rw * 4` when `rw < full_width`) and updates CPU/GPU mip levels `1..N` ONCE
    /// per level across coalesced dirty regions instead of `11 × rect_count` separate `write_texture` calls.
    pub fn upload_texture_rects_bgra(
        &mut self,
        tex_key: u64,
        full_width: u32,
        full_height: u32,
        rects_xywh: &[[u32; 4]],
        full_pixels_argb: &[u32],
        revision: u64,
    ) -> bool {
        if rects_xywh.is_empty() {
            return true;
        }
        let Some(entry) = self.textures.get_mut(&tex_key) else {
            return self.upload_texture_bgra(tex_key, full_width, full_height, full_pixels_argb, revision);
        };
        if entry.width != full_width || entry.height != full_height {
            return self.upload_texture_bgra(tex_key, full_width, full_height, full_pixels_argb, revision);
        }
        if full_pixels_argb.len() < (full_width as usize) * (full_height as usize) {
            return false;
        }
        let average = averaging(self.colour_textures.contains(&tex_key));
        let mip_levels = entry.texture.mip_level_count();
        let expected_cpu_mips = (mip_levels as usize).saturating_sub(1);
        if entry.mip_levels_cpu.len() != expected_cpu_mips {
            return self.upload_texture_bgra(tex_key, full_width, full_height, full_pixels_argb, revision);
        }
        let mut level_rects = std::mem::take(&mut self.mip_rects_scratch);
        level_rects.clear();
        level_rects.reserve(rects_xywh.len());
        for &[x, y, rw, rh] in rects_xywh {
            if rw == 0 || rh == 0 || x + rw > full_width || y + rh > full_height {
                self.mip_rects_scratch = level_rects;
                return false;
            }
            level_rects.push([x, y, x + rw, y + rh]);
        }

        let fw = full_width as usize;
        let mut upload_scratch = std::mem::take(&mut self.mip_upload_scratch);

        // 1. Mip 0: tightly pack sub-rects so `queue.write_texture` never stages full-row stride!
        for &[x0, y0, x1, y1] in &level_rects {
            let rw = x1 - x0;
            let rh = y1 - y0;
            if rw == full_width {
                let first_px = (y0 as usize) * fw;
                let last_px = (y1 as usize) * fw;
                let span = &full_pixels_argb[first_px..last_px];
                if !entry.has_non_black_rgb && has_non_black_rgb_slice(span) {
                    entry.has_non_black_rgb = true;
                }
                let raw = bytemuck::cast_slice::<u32, u8>(span);
                self.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &entry.texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x: 0, y: y0, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    raw,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: if rh > 1 { Some(full_width * 4) } else { None },
                        rows_per_image: Some(rh),
                    },
                    wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
                );
            } else {
                let rw_u = rw as usize;
                let rh_u = rh as usize;
                let total_px = rw_u * rh_u;
                upload_scratch.resize(total_px, 0);
                for row in 0..rh_u {
                    let src_off = ((y0 as usize) + row) * fw + (x0 as usize);
                    let dst_off = row * rw_u;
                    upload_scratch[dst_off..dst_off + rw_u]
                        .copy_from_slice(&full_pixels_argb[src_off..src_off + rw_u]);
                }
                if !entry.has_non_black_rgb && has_non_black_rgb_slice(&upload_scratch[..total_px]) {
                    entry.has_non_black_rgb = true;
                }
                self.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &entry.texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x: x0, y: y0, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytemuck::cast_slice::<u32, u8>(&upload_scratch[..total_px]),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: if rh > 1 { Some(rw * 4) } else { None },
                        rows_per_image: Some(rh),
                    },
                    wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
                );
            }
        }

        // 2. Mip levels 1..mip_levels: coalesce dirty rects ONCE per level before downsampling & uploading.
        let (mut pw, mut ph) = (full_width, full_height);
        for level in 1..mip_levels {
            let lw = (pw / 2).max(1);
            let lh = (ph / 2).max(1);
            for r in &mut level_rects {
                let lx0 = (r[0] / 2).min(lw - 1);
                let ly0 = (r[1] / 2).min(lh - 1);
                let lx1 = (r[2].saturating_sub(1) / 2).min(lw - 1) + 1;
                let ly1 = (r[3].saturating_sub(1) / 2).min(lh - 1) + 1;
                *r = [lx0, ly0, lx1, ly1];
            }
            coalesce_mip_rects(&mut level_rects);
            let dst_idx = (level - 1) as usize;
            let (src_slice, dst_slice): (&[u32], &mut [u32]) = if level == 1 {
                (full_pixels_argb, entry.mip_levels_cpu[0].as_mut_slice())
            } else {
                let (head, tail) = entry.mip_levels_cpu.split_at_mut(dst_idx);
                (head[dst_idx - 1].as_slice(), tail[0].as_mut_slice())
            };
            for &[lx0, ly0, lx1, ly1] in &level_rects {
                let lr_w = lx1 - lx0;
                let lr_h = ly1 - ly0;
                let upload_slice: &[u32] = if lx0 == 0 && lr_w == lw {
                    downsample_box_band_argb(src_slice, pw, ph, dst_slice, lw, lh, ly0, ly1, average);
                    let first = (ly0 as usize) * (lw as usize);
                    let last = (ly1 as usize) * (lw as usize);
                    &dst_slice[first..last]
                } else {
                    downsample_box_region_argb(
                        src_slice,
                        pw,
                        ph,
                        dst_slice,
                        lw,
                        lh,
                        [lx0, ly0, lx1, ly1],
                        &mut upload_scratch,
                        average,
                    );
                    let px_len = (lr_w as usize) * (lr_h as usize);
                    &upload_scratch[..px_len]
                };
                self.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &entry.texture,
                        mip_level: level,
                        origin: wgpu::Origin3d { x: lx0, y: ly0, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    bytemuck::cast_slice::<u32, u8>(upload_slice),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: if lr_h > 1 { Some(lr_w * 4) } else { None },
                        rows_per_image: Some(lr_h),
                    },
                    wgpu::Extent3d { width: lr_w, height: lr_h, depth_or_array_layers: 1 },
                );
            }
            pw = lw;
            ph = lh;
        }
        self.mip_upload_scratch = upload_scratch;
        self.mip_rects_scratch = level_rects;
        entry.revision = revision;
        true
    }

    pub fn remove_texture(&mut self, tex_key: u64) {
        self.textures.remove(&tex_key);
        self.colour_textures.remove(&tex_key);
    }

    /// Renders a full frame synchronously into `out_bgra` (length >= `width * height * 4`).
    /// Drains any previously queued async readback slots first so switching between interactive
    /// pipelined drags and synchronous screenshots/settles is always safe.
    pub fn render_frame(
        &mut self,
        scene: &mut Scene,
        desc: &GpuFrameDesc,
        draws: &[GpuMeshDraw],
        overlays: &GpuOverlayDesc,
        out_bgra: &mut [u8],
    ) -> Result<usize, String> {
        let w = desc.width.max(1);
        let h = desc.height.max(1);
        let expected_bytes = (w as usize) * (h as usize) * 4;
        if out_bgra.len() < expected_bytes {
            return Err(format!("Output buffer too small: need {expected_bytes}, got {}", out_bgra.len()));
        }
        self.ensure_targets(w, h);
        self.drain_and_discard_pending_slots()?;
        self.encode_and_submit_to_slot(scene, desc, draws, overlays, 0)?;
        self.wait_for_slot_ready(0)?;
        let written = self
            .targets
            .as_mut()
            .expect("FrameTargets initialized")
            .copy_ready_slot_to_bgra(0, out_bgra);
        self.stats.frames_read_back += 1;
        Ok(written)
    }

    /// Interactive double-buffered async render: harvests any completed staging slot into `out_bgra`
    /// without blocking, submits the new frame into an idle staging slot, and arms `map_async(Read)`
    /// so CPU and GPU overlap during continuous orbits, sculpt strokes, and Edit-mode drags.
    ///
    /// Returns `expected_bytes` when a finished frame was copied into `out_bgra`, or `0` on the
    /// initial frame while the first GPU copy is still in flight (caller retains previous bitmap).
    /// Blocks (`blocking_wait_count += 1`) ONLY if both staging slots are simultaneously occupied.
    pub fn render_frame_pipelined(
        &mut self,
        scene: &mut Scene,
        desc: &GpuFrameDesc,
        draws: &[GpuMeshDraw],
        overlays: &GpuOverlayDesc,
        out_bgra: &mut [u8],
    ) -> Result<usize, String> {
        let w = desc.width.max(1);
        let h = desc.height.max(1);
        let expected_bytes = (w as usize) * (h as usize) * 4;
        if out_bgra.len() < expected_bytes {
            return Err(format!("Output buffer too small: need {expected_bytes}, got {}", out_bgra.len()));
        }
        self.ensure_targets(w, h);

        #[cfg(test)]
        let skip_poll = self.defer_async_poll_for_test;
        #[cfg(not(test))]
        let skip_poll = false;

        if !skip_poll {
            self.device.poll(wgpu::Maintain::Poll);
            self.advance_pending_slots()?;
        }

        // 1. Harvest the newest already-ready slot without blocking (discard any older ready slot).
        let mut bytes_written = 0usize;
        if let Some(targets) = self.targets.as_mut() {
            let newest_ready = (0..READBACK_RING_LEN)
                .filter(|&i| targets.readback_slots[i].is_ready())
                .max_by_key(|&i| targets.readback_slots[i].frame_seq);
            if let Some(idx) = newest_ready {
                bytes_written = targets.copy_ready_slot_to_bgra(idx, out_bgra);
                self.stats.frames_read_back += 1;
                for i in 0..READBACK_RING_LEN {
                    if i != idx {
                        targets.readback_slots[i].discard_if_ready();
                    }
                }
            }
        }

        // 2. Pick an idle staging slot; ONLY block-wait if both slots are still occupied (backpressure).
        let idle_slot = self
            .targets
            .as_ref()
            .and_then(|t| (0..READBACK_RING_LEN).find(|&i| t.readback_slots[i].is_idle()));
        let submit_slot = match idle_slot {
            Some(idx) => idx,
            None => {
                let oldest = self
                    .targets
                    .as_ref()
                    .and_then(|t| {
                        (0..READBACK_RING_LEN)
                            .filter(|&i| t.readback_slots[i].is_pending())
                            .min_by_key(|&i| t.readback_slots[i].frame_seq)
                    })
                    .unwrap_or(0);
                self.wait_for_slot_ready(oldest)?;
                if bytes_written == 0 {
                    bytes_written = self
                        .targets
                        .as_mut()
                        .expect("FrameTargets initialized")
                        .copy_ready_slot_to_bgra(oldest, out_bgra);
                    self.stats.frames_read_back += 1;
                } else if let Some(targets) = self.targets.as_mut() {
                    targets.readback_slots[oldest].discard_if_ready();
                }
                oldest
            }
        };

        // 3. Encode and submit the new frame into `submit_slot` and arm non-blocking map_async.
        self.encode_and_submit_to_slot(scene, desc, draws, overlays, submit_slot)?;
        if !skip_poll {
            self.device.poll(wgpu::Maintain::Poll);
        }
        Ok(bytes_written)
    }

    /// Flushes any in-flight pipelined readback slot, copying the latest completed frame into
    /// `out_bgra` and unmapping all staging slots. Returns bytes written (`0` if nothing pending).
    pub fn flush_readback(&mut self, out_bgra: &mut [u8]) -> Result<usize, String> {
        let Some(targets) = self.targets.as_ref() else {
            return Ok(0);
        };
        let expected_bytes = (targets.width as usize) * (targets.height as usize) * 4;
        if out_bgra.len() < expected_bytes {
            return Err(format!("Output buffer too small: need {expected_bytes}, got {}", out_bgra.len()));
        }
        let has_any = targets.readback_slots.iter().any(|s| !s.is_idle());
        if !has_any {
            return Ok(0);
        }

        self.device.poll(wgpu::Maintain::Poll);
        self.advance_pending_slots()?;

        let newest = self
            .targets
            .as_ref()
            .and_then(|t| {
                (0..READBACK_RING_LEN)
                    .filter(|&i| !t.readback_slots[i].is_idle())
                    .max_by_key(|&i| t.readback_slots[i].frame_seq)
            });
        let Some(newest_idx) = newest else {
            return Ok(0);
        };

        if self.targets.as_ref().is_some_and(|t| t.readback_slots[newest_idx].is_pending()) {
            self.wait_for_slot_ready(newest_idx)?;
        }
        let written = self
            .targets
            .as_mut()
            .expect("FrameTargets initialized")
            .copy_ready_slot_to_bgra(newest_idx, out_bgra);
        self.stats.frames_read_back += 1;

        // Clean up any older slot that was also in flight.
        self.drain_and_discard_pending_slots()?;
        Ok(written)
    }

    /// Copies a frame that finished drawing since the last harvest into `out_bgra`, without waiting
    /// and without drawing a new one. Returns the bytes written, or `0` while no newer frame is ready.
    ///
    /// A pipelined frame otherwise stays unseen until the next frame is drawn. A stroke calls this
    /// between its steps, so what it drew a step ago is on screen before the next step's work starts.
    pub fn take_ready_frame(&mut self, out_bgra: &mut [u8]) -> Result<usize, String> {
        let Some(targets) = self.targets.as_ref() else {
            return Ok(0);
        };
        let expected_bytes = (targets.width as usize) * (targets.height as usize) * 4;
        if out_bgra.len() < expected_bytes {
            return Err(format!("Output buffer too small: need {expected_bytes}, got {}", out_bgra.len()));
        }
        if targets.readback_slots.iter().all(|s| s.is_idle()) {
            return Ok(0);
        }

        #[cfg(test)]
        let skip_poll = self.defer_async_poll_for_test;
        #[cfg(not(test))]
        let skip_poll = false;
        if !skip_poll {
            self.device.poll(wgpu::Maintain::Poll);
            self.advance_pending_slots()?;
        }

        let targets = self.targets.as_mut().expect("FrameTargets initialized");
        let newest_ready = (0..READBACK_RING_LEN)
            .filter(|&i| targets.readback_slots[i].is_ready())
            .max_by_key(|&i| targets.readback_slots[i].frame_seq);
        let Some(idx) = newest_ready else {
            return Ok(0);
        };
        let written = targets.copy_ready_slot_to_bgra(idx, out_bgra);
        self.stats.frames_read_back += 1;
        for i in 0..READBACK_RING_LEN {
            if i != idx {
                targets.readback_slots[i].discard_if_ready();
            }
        }
        Ok(written)
    }

    fn advance_pending_slots(&mut self) -> Result<(), String> {
        if let Some(targets) = self.targets.as_mut() {
            for slot in &mut targets.readback_slots {
                slot.try_advance()?;
            }
        }
        Ok(())
    }

    fn wait_for_slot_ready(&mut self, slot_idx: usize) -> Result<(), String> {
        let is_pending = self
            .targets
            .as_ref()
            .is_some_and(|t| t.readback_slots[slot_idx].is_pending());
        if !is_pending {
            return Ok(());
        }
        self.stats.blocking_wait_count += 1;
        self.device.poll(wgpu::Maintain::Wait);
        let targets = self.targets.as_mut().expect("FrameTargets initialized");
        let prev = std::mem::replace(&mut targets.readback_slots[slot_idx].state, ReadbackState::Idle);
        if let ReadbackState::Pending(rx) = prev {
            rx.recv()
                .map_err(|e| format!("GPU readback channel closed: {e}"))?
                .map_err(|e| format!("GPU readback map failed: {e}"))?;
            targets.readback_slots[slot_idx].state = ReadbackState::Ready;
        }
        // Opportunistically advance the sibling slot if the same Wait completed it too.
        for i in 0..READBACK_RING_LEN {
            if i != slot_idx {
                let _ = targets.readback_slots[i].try_advance();
            }
        }
        Ok(())
    }

    fn drain_and_discard_pending_slots(&mut self) -> Result<(), String> {
        let any_pending = self
            .targets
            .as_ref()
            .is_some_and(|t| t.readback_slots.iter().any(|s| s.is_pending()));
        if any_pending {
            self.device.poll(wgpu::Maintain::Poll);
            let _ = self.advance_pending_slots();
            let still_pending = self
                .targets
                .as_ref()
                .is_some_and(|t| t.readback_slots.iter().any(|s| s.is_pending()));
            if still_pending {
                self.device.poll(wgpu::Maintain::Wait);
                if let Some(targets) = self.targets.as_mut() {
                    for slot in &mut targets.readback_slots {
                        match std::mem::replace(&mut slot.state, ReadbackState::Idle) {
                            ReadbackState::Pending(rx) => {
                                if matches!(rx.recv(), Ok(Ok(()))) {
                                    slot.buf.unmap();
                                }
                                slot.frame_seq = 0;
                            }
                            ReadbackState::Ready => {
                                slot.buf.unmap();
                                slot.frame_seq = 0;
                            }
                            ReadbackState::Idle => {}
                        }
                    }
                }
            }
        }
        if let Some(targets) = self.targets.as_mut() {
            for slot in &mut targets.readback_slots {
                slot.discard_if_ready();
            }
        }
        Ok(())
    }

    fn ensure_targets(&mut self, w: u32, h: u32) {
        let need_resize = self
            .targets
            .as_ref()
            .is_none_or(|t| t.width != w || t.height != h);
        if !need_resize {
            return;
        }
        let _ = self.drain_and_discard_pending_slots();
        let new_targets = FrameTargets::new(&self.device, w, h, self.sample_count);
        let new_bgs = TargetBindGroups {
            outline_comp_bg: tex_sample_bg(
                &self.device,
                &self.pipelines.tex_sample_bgl,
                &self.outline_comp_ubo,
                &self.defaults.linear_sampler,
                &new_targets.outline_mask_view,
            ),
        };
        self.targets = Some(new_targets);
        self.target_bgs = Some(new_bgs);
        self.outline_mask_key.clear();
    }

    fn encode_and_submit_to_slot(
        &mut self,
        scene: &mut Scene,
        desc: &GpuFrameDesc,
        draws: &[GpuMeshDraw],
        overlays: &GpuOverlayDesc,
        slot_idx: usize,
    ) -> Result<(), String> {
        let w = desc.width.max(1);
        let h = desc.height.max(1);

        // 2. Sync all referenced meshes from Scene into resident GPU VBOs/IBOs.
        for d in draws {
            self.sync_mesh(scene, d.mesh_id);
        }

        // 3. Gather per-draw-call mesh bind group indices (cached by UBO slot + texture view generations).
        let mut draw_batches = std::mem::take(&mut self.draw_batches_scratch);
        let mut emissive_batches = std::mem::take(&mut self.emissive_batches_scratch);
        draw_batches.clear();
        emissive_batches.clear();
        let mut any_selected = false;

        let (shading_mode, disp_scale_fixed) = unpack_shading_and_displacement(desc.shading_mode);

        let want_bloom = desc.bloom != 0
            && desc.channel_solo == 0
            && matches!(shading_mode, 0 | 4 | 5);

        let any_emissive = want_bloom
            && draws.iter().any(|d| {
                let Some(mesh_buf) = self.meshes.get(&d.mesh_id) else {
                    return false;
                };
                let slots: &[GpuMaterialSlot] = if d.slots_ptr.is_null() || d.slot_count == 0 {
                    &[]
                } else {
                    unsafe { std::slice::from_raw_parts(d.slots_ptr, d.slot_count as usize) }
                };
                mesh_buf.runs.iter().any(|run| {
                    let slot_cfg = slots
                        .get(run.slot as usize)
                        .or_else(|| slots.first())
                        .copied()
                        .unwrap_or_default();
                    self.textures.get(&slot_cfg.emissive_tex_key).is_some_and(|e| e.has_non_black_rgb)
                })
            });

        let mut ubo_idx = 0usize;
        let mut em_ubo_idx = 0usize;

        for d in draws {
            if d.selected != 0 {
                any_selected = true;
            }
            let Some(mesh_buf) = self.meshes.get(&d.mesh_id) else {
                continue;
            };
            let slots: &[GpuMaterialSlot] = if d.slots_ptr.is_null() || d.slot_count == 0 {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(d.slots_ptr, d.slot_count as usize) }
            };

            for run in &mesh_buf.runs {
                let slot_cfg = slots
                    .get(run.slot as usize)
                    .or_else(|| slots.first())
                    .copied()
                    .unwrap_or_default();

                let base_entry = self.textures.get(&slot_cfg.base_tex_key);
                let aorm_entry = self.textures.get(&slot_cfg.aorm_tex_key);
                let em_entry = self.textures.get(&slot_cfg.emissive_tex_key);
                let norm_entry = self.textures.get(&slot_cfg.normal_tex_key);
                let openpbr_entry = self.textures.get(&slot_cfg.openpbr_tex_key);

                ensure_ubo_pool(&self.device, &mut self.mesh_ubos, ubo_idx + 1, "ubo_mesh", std::mem::size_of::<MeshUniforms>());
                if self.mesh_bgs.len() < self.mesh_ubos.len() {
                    self.mesh_bgs.resize_with(self.mesh_ubos.len(), || None);
                }
                let mesh_u = MeshUniforms {
                    view_proj: desc.view_proj,
                    camera_view_dir_ortho: [
                        desc.camera_view_dir[0],
                        desc.camera_view_dir[1],
                        desc.camera_view_dir[2],
                        if desc.camera_ortho != 0 { 1.0 } else { 0.0 },
                    ],
                    camera_right_shading: [
                        desc.camera_right[0],
                        desc.camera_right[1],
                        desc.camera_right[2],
                        shading_mode as f32,
                    ],
                    camera_up_solo: [
                        desc.camera_up[0],
                        desc.camera_up[1],
                        desc.camera_up[2],
                        desc.channel_solo as f32,
                    ],
                    camera_pos_opacity: [
                        desc.camera_pos[0],
                        desc.camera_pos[1],
                        desc.camera_pos[2],
                        d.opacity.clamp(0.0, 1.0),
                    ],
                    tex_flags: [
                        colour_flag(base_entry),
                        i32::from(aorm_entry.is_some()),
                        colour_flag(em_entry),
                        i32::from(norm_entry.is_some()),
                    ],
                    udim_grid: [
                        slot_cfg.udim_cols.max(1),
                        slot_cfg.udim_rows.max(1),
                        i32::from(openpbr_entry.is_some()),
                        disp_scale_fixed,
                    ],
                };
                self.queue.write_buffer(&self.mesh_ubos[ubo_idx], 0, bytemuck::bytes_of(&mesh_u));

                let repeats = slot_cfg.udim_cols <= 1 && slot_cfg.udim_rows <= 1;
                let sampler = self.defaults.material_sampler(repeats);
                let bg_key = MeshBgKey {
                    repeats,
                    base: base_entry.map_or((0, 0), |e| (slot_cfg.base_tex_key, e.alloc_gen)),
                    aorm: aorm_entry.map_or((0, 0), |e| (slot_cfg.aorm_tex_key, e.alloc_gen)),
                    emissive: em_entry.map_or((0, 0), |e| (slot_cfg.emissive_tex_key, e.alloc_gen)),
                    normal: norm_entry.map_or((0, 0), |e| (slot_cfg.normal_tex_key, e.alloc_gen)),
                    openpbr: openpbr_entry.map_or((0, 0), |e| (slot_cfg.openpbr_tex_key, e.alloc_gen)),
                };
                if !matches!(self.mesh_bgs[ubo_idx], Some((k, _)) if k == bg_key) {
                    let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("bg_mesh"),
                        layout: &self.pipelines.mesh_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.mesh_ubos[ubo_idx].as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(
                                    &base_entry.unwrap_or(&self.defaults.white).view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(
                                    &aorm_entry.unwrap_or(&self.defaults.aorm).view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::TextureView(
                                    &em_entry.unwrap_or(&self.defaults.black).view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::TextureView(
                                    &norm_entry.unwrap_or(&self.defaults.flat_normal).view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: wgpu::BindingResource::TextureView(
                                    &openpbr_entry.unwrap_or(&self.defaults.black).view,
                                ),
                            },
                        ],
                    });
                    self.mesh_bgs[ubo_idx] = Some((bg_key, bg));
                    self.mesh_bg_create_count += 1;
                }
                let front = usize::from(self.hidden_backs.get(&d.mesh_id).is_some_and(|hidden| hidden.contains(run.slot)));
                draw_batches.push((d.mesh_id, run.first_index, run.index_count, ubo_idx, d.selected != 0, front));
                ubo_idx += 1;

                if any_emissive {
                    ensure_ubo_pool(
                        &self.device,
                        &mut self.emissive_ubos,
                        em_ubo_idx + 1,
                        "ubo_emissive",
                        std::mem::size_of::<EmissiveUniforms>(),
                    );
                    if self.emissive_bgs.len() < self.emissive_ubos.len() {
                        self.emissive_bgs.resize_with(self.emissive_ubos.len(), || None);
                    }
                    let em_u = EmissiveUniforms {
                        view_proj: desc.view_proj,
                        flags: [
                            colour_flag(em_entry),
                            slot_cfg.udim_cols.max(1),
                            slot_cfg.udim_rows.max(1),
                            0,
                        ],
                    };
                    self.queue.write_buffer(&self.emissive_ubos[em_ubo_idx], 0, bytemuck::bytes_of(&em_u));
                    let em_key = EmissiveBgKey {
                        repeats,
                        emissive: em_entry.map_or((0, 0), |e| (slot_cfg.emissive_tex_key, e.alloc_gen)),
                    };
                    if !matches!(self.emissive_bgs[em_ubo_idx], Some((k, _)) if k == em_key) {
                        let em_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("bg_emissive"),
                            layout: &self.pipelines.tex_sample_bgl,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: self.emissive_ubos[em_ubo_idx].as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::Sampler(sampler),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::TextureView(
                                        &em_entry.unwrap_or(&self.defaults.black).view,
                                    ),
                                },
                            ],
                        });
                        self.emissive_bgs[em_ubo_idx] = Some((em_key, em_bg));
                        self.mesh_bg_create_count += 1;
                    }
                    emissive_batches.push((d.mesh_id, run.first_index, run.index_count, em_ubo_idx, front));
                    em_ubo_idx += 1;
                }
            }
        }

        // 4. Upload frame-level uniforms and overlay vertex buffers (static bind groups are cached).
        let do_bloom = want_bloom && any_emissive && !emissive_batches.is_empty();
        let targets = self.targets.as_mut().expect("FrameTargets initialized");
        if do_bloom && targets.bloom.is_none() {
            let bloom = Bloom::new(&self.device, &self.queue, &self.pipelines, &self.defaults.linear_sampler, w, h);
            targets.bloom = Some(bloom);
        }
        let targets = self.targets.as_ref().expect("FrameTargets initialized");
        let bloom = targets.bloom.as_ref().filter(|_| do_bloom);
        let target_bgs = self.target_bgs.as_ref().expect("TargetBindGroups initialized");

        let backdrop_u = BackdropUniforms {
            top_color: desc.top_color,
            bottom_color: desc.bottom_color,
        };
        self.queue.write_buffer(&self.backdrop_ubo, 0, bytemuck::bytes_of(&backdrop_u));

        let draw_grid = desc.show_grid != 0 && desc.grid_line_color[3] > 0.0;
        if draw_grid {
            let fwd = [
                -desc.camera_view_dir[0],
                -desc.camera_view_dir[1],
                -desc.camera_view_dir[2],
            ];
            let grid_u = GridUniforms {
                view_proj: desc.view_proj,
                eye_ortho: [
                    desc.camera_pos[0],
                    desc.camera_pos[1],
                    desc.camera_pos[2],
                    if desc.camera_ortho != 0 { 1.0 } else { 0.0 },
                ],
                fwd_distance: [fwd[0], fwd[1], fwd[2], desc.camera_distance],
                right_minor_step: [
                    desc.camera_right[0],
                    desc.camera_right[1],
                    desc.camera_right[2],
                    desc.grid_minor_step.max(1e-4),
                ],
                up_fade_radius: [
                    desc.camera_up[0],
                    desc.camera_up[1],
                    desc.camera_up[2],
                    desc.grid_fade_radius.max(1.0),
                ],
                half_size_center_xz: [
                    desc.grid_half_size[0],
                    desc.grid_half_size[1],
                    desc.grid_center_xz[0],
                    desc.grid_center_xz[1],
                ],
                line_color: desc.grid_line_color,
                axis_x_color: desc.grid_axis_x_color,
                axis_z_color: desc.grid_axis_z_color,
            };
            self.queue.write_buffer(&self.grid_ubo, 0, bytemuck::bytes_of(&grid_u));
        }

        if any_selected {
            let oc_u = OutlineCompUniforms {
                outline_color: desc.outline_color,
                texel_size: [1.0 / (w as f32), 1.0 / (h as f32), 0.0, 0.0],
            };
            self.queue.write_buffer(&self.outline_comp_ubo, 0, bytemuck::bytes_of(&oc_u));
        }

        // The outline mask is every selected mesh drawn flat with no depth test: a second pass over
        // all their triangles. It only depends on the camera, the selected index ranges and the
        // vertex data, so while those stand still (a paint stroke, an idle viewport) last frame's
        // mask is still right. Height displacement moves vertices by a texture, so it always redraws.
        let mut mask_key = std::mem::take(&mut self.outline_mask_key_scratch);
        mask_key.clear();
        if any_selected && disp_scale_fixed == 0 {
            mask_key.push(self.geometry_epoch);
            mask_key.extend(desc.view_proj.iter().map(|f| u64::from(f.to_bits())));
            for &(mesh_id, first_index, index_count, _, selected, _) in &draw_batches {
                if selected {
                    mask_key.extend([mesh_id, u64::from(first_index), u64::from(index_count)]);
                }
            }
        }
        let draw_outline_mask = any_selected && (mask_key.is_empty() || mask_key != self.outline_mask_key);
        if draw_outline_mask {
            std::mem::swap(&mut self.outline_mask_key, &mut mask_key);
            self.outline_mask_passes += 1;
        }
        self.outline_mask_key_scratch = mask_key;

        let ov_depth_u = OverlayUniforms {
            view_proj: desc.view_proj,
            viewport_bias: [w as f32, h as f32, 0.000045, 0.0],
            camera_view_dir: [desc.camera_view_dir[0], desc.camera_view_dir[1], desc.camera_view_dir[2], 0.0],
        };
        let ov_top_u = OverlayUniforms {
            view_proj: desc.view_proj,
            viewport_bias: [w as f32, h as f32, 0.00012, 0.0],
            camera_view_dir: [desc.camera_view_dir[0], desc.camera_view_dir[1], desc.camera_view_dir[2], 0.0],
        };
        self.queue.write_buffer(&self.overlay_depth_ubo, 0, bytemuck::bytes_of(&ov_depth_u));
        self.queue.write_buffer(&self.overlay_top_ubo, 0, bytemuck::bytes_of(&ov_top_u));

        let depth_line_bytes = float_slice_bytes(overlays.depth_line_verts, overlays.depth_line_vert_count, 7);
        let overlay_line_bytes = float_slice_bytes(overlays.overlay_line_verts, overlays.overlay_line_vert_count, 7);
        let depth_point_bytes = float_slice_bytes(overlays.depth_point_verts, overlays.depth_point_vert_count, 10);
        let overlay_point_bytes = float_slice_bytes(overlays.overlay_point_verts, overlays.overlay_point_vert_count, 10);
        let sym_plane_bytes = float_slice_bytes(overlays.sym_plane_verts, overlays.sym_plane_vert_count, 12);
        let depth_tri_bytes = float_slice_bytes(overlays.depth_tri_verts, overlays.depth_tri_vert_count, 7);

        let gens = self.overlay_gens;
        let uploads = [
            self.depth_lines_vbo.upload(&self.device, &self.queue, "vbo_depth_lines", depth_line_bytes, gens.depth_lines_gen),
            self.overlay_lines_vbo.upload(&self.device, &self.queue, "vbo_overlay_lines", overlay_line_bytes, gens.overlay_lines_gen),
            self.depth_points_vbo.upload(&self.device, &self.queue, "vbo_depth_points", depth_point_bytes, gens.depth_points_gen),
            self.overlay_points_vbo.upload(&self.device, &self.queue, "vbo_overlay_points", overlay_point_bytes, gens.overlay_points_gen),
            self.sym_planes_vbo.upload(&self.device, &self.queue, "vbo_sym_planes", sym_plane_bytes, gens.sym_planes_gen),
            self.depth_tris_vbo.upload(&self.device, &self.queue, "vbo_depth_tris", depth_tri_bytes, gens.depth_tris_gen),
        ];
        for (hashed, uploaded, did_upload) in uploads {
            self.stats.overlay_hash_bytes += hashed;
            self.stats.overlay_upload_bytes += uploaded;
            if did_upload {
                self.stats.overlay_upload_count += 1;
            }
        }

        // 5. Encode render passes.
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("dittomesh_viewport_encoder"),
        });

        // Pass 1: Selection outline mask.
        if draw_outline_mask {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pass_outline_mask"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.outline_mask_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            for &(mesh_id, first_index, index_count, bg_idx, selected, front) in &draw_batches {
                if !selected {
                    continue;
                }
                pass.set_pipeline(&self.pipelines.outline_mask[front]);
                if let (Some(mb), Some((_, bg))) = (self.meshes.get(&mesh_id), self.mesh_bgs[bg_idx].as_ref()) {
                    pass.set_bind_group(0, bg, &[]);
                    pass.set_vertex_buffer(0, mb.vertex_buf.slice(..));
                    pass.set_index_buffer(mb.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(first_index..(first_index + index_count), 0, 0..1);
                }
            }
        }

        // Pass 2: The light around what glows.
        if let Some(bloom) = bloom {
            bloom.encode(&mut encoder, &self.pipelines, |pass| {
                for &(mesh_id, first_index, index_count, bg_idx, front) in &emissive_batches {
                    pass.set_pipeline(&self.pipelines.bloom_emissive[front]);
                    if let (Some(mb), Some((_, bg))) = (self.meshes.get(&mesh_id), self.emissive_bgs[bg_idx].as_ref()) {
                        pass.set_bind_group(0, bg, &[]);
                        pass.set_vertex_buffer(0, mb.vertex_buf.slice(..));
                        pass.set_index_buffer(mb.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(first_index..(first_index + index_count), 0, 0..1);
                    }
                }
            });
        }

        // Pass 3: Main MSAA color + depth pass (resolving directly to resolve_color). The glow is added to a finished
        // picture, so with one, what lies over the meshes waits for a second pass on the same depths.
        {
            let begin = |encoder: &mut wgpu::CommandEncoder, label: &str, into: &wgpu::TextureView, depth: wgpu::Operations<f32>| {
                let (color_view, resolve_target) = match &targets.msaa_color_view {
                    Some(msaa_view) => (msaa_view, Some(into)),
                    None => (into, None),
                };
                encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(label),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: color_view,
                        resolve_target,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: desc.top_color[0] as f64,
                                g: desc.top_color[1] as f64,
                                b: desc.top_color[2] as f64,
                                a: 1.0,
                            }),
                            store: if resolve_target.is_some() {
                                wgpu::StoreOp::Discard
                            } else {
                                wgpu::StoreOp::Store
                            },
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.depth_view,
                        depth_ops: Some(depth),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                })
                .forget_lifetime()
            };
            let store = if bloom.is_some() { wgpu::StoreOp::Store } else { wgpu::StoreOp::Discard };
            let into = bloom.map_or(&targets.resolve_color_view, |bloom| &bloom.behind);
            let mut pass = begin(&mut encoder, "pass_viewport_main", into, wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store });

            // 3a. Backdrop gradient.
            pass.set_pipeline(&self.pipelines.backdrop);
            pass.set_bind_group(0, &self.backdrop_bg, &[]);
            pass.draw(0..3, 0..1);

            // 3b. Meshes (unless pure Wireframe mode = 2).
            if shading_mode != 2 {
                for &(mesh_id, first_index, index_count, bg_idx, _, front) in &draw_batches {
                    // X-ray shows what lies behind a surface, so it leaves no side out.
                    let xray = shading_mode == 3;
                    pass.set_pipeline(if xray { &self.pipelines.mesh_xray } else { &self.pipelines.mesh_opaque[front] });
                    if let (Some(mb), Some((_, bg))) = (self.meshes.get(&mesh_id), self.mesh_bgs[bg_idx].as_ref()) {
                        pass.set_bind_group(0, bg, &[]);
                        pass.set_vertex_buffer(0, mb.vertex_buf.slice(..));
                        pass.set_index_buffer(mb.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(first_index..(first_index + index_count), 0, 0..1);
                    }
                }
            }

            // 3c. Depth-tested adaptive world ground grid.
            if draw_grid {
                pass.set_pipeline(&self.pipelines.grid);
                pass.set_bind_group(0, &self.grid_bg, &[]);
                pass.draw(0..3, 0..1);
            }

            // 3d. The glow, over the whole picture so far.
            if let Some(bloom) = bloom {
                drop(pass);
                let kept = wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Discard };
                pass = begin(&mut encoder, "pass_viewport_over", &targets.resolve_color_view, kept);
                pass.set_pipeline(&self.pipelines.bloom_shine);
                pass.set_bind_group(0, &bloom.shine_bg, &[]);
                pass.draw(0..3, 0..1);
            }

            // 3e. Anti-aliased selection silhouette outline.
            if any_selected {
                pass.set_pipeline(&self.pipelines.outline_comp);
                pass.set_bind_group(0, &target_bgs.outline_comp_bg, &[]);
                pass.draw(0..3, 0..1);
            }

            // 3f. Depth-tested overlays (selected faces, symmetry planes, wireframe/edit edges, vertex dots).
            if overlays.depth_tri_vert_count > 0 {
                if let Some(ref vbo) = self.depth_tris_vbo.buf {
                    pass.set_pipeline(&self.pipelines.tri_depth);
                    pass.set_bind_group(0, &self.overlay_depth_bg, &[]);
                    pass.set_vertex_buffer(0, vbo.slice(..depth_tri_bytes.len() as u64));
                    pass.draw(0..overlays.depth_tri_vert_count, 0..1);
                }
            }
            if overlays.sym_plane_vert_count > 0 {
                if let Some(ref vbo) = self.sym_planes_vbo.buf {
                    pass.set_pipeline(&self.pipelines.sym_plane);
                    pass.set_bind_group(0, &self.overlay_depth_bg, &[]);
                    pass.set_vertex_buffer(0, vbo.slice(..sym_plane_bytes.len() as u64));
                    pass.draw(0..overlays.sym_plane_vert_count, 0..1);
                }
            }
            if overlays.depth_line_vert_count > 0 {
                if let Some(ref vbo) = self.depth_lines_vbo.buf {
                    pass.set_pipeline(&self.pipelines.line_depth);
                    pass.set_bind_group(0, &self.overlay_depth_bg, &[]);
                    pass.set_vertex_buffer(0, vbo.slice(..depth_line_bytes.len() as u64));
                    pass.draw(0..overlays.depth_line_vert_count, 0..1);
                }
            }
            if overlays.depth_point_vert_count > 0 {
                if let Some(ref vbo) = self.depth_points_vbo.buf {
                    pass.set_pipeline(&self.pipelines.point_depth);
                    pass.set_bind_group(0, &self.overlay_depth_bg, &[]);
                    pass.set_vertex_buffer(0, vbo.slice(..depth_point_bytes.len() as u64));
                    pass.draw(0..overlays.depth_point_vert_count, 0..1);
                }
            }

            // 3g. Always-on-top overlays (gizmos, brush ring, bones, measure lines).
            if overlays.overlay_line_vert_count > 0 {
                if let Some(ref vbo) = self.overlay_lines_vbo.buf {
                    pass.set_pipeline(&self.pipelines.line_overlay);
                    pass.set_bind_group(0, &self.overlay_top_bg, &[]);
                    pass.set_vertex_buffer(0, vbo.slice(..overlay_line_bytes.len() as u64));
                    pass.draw(0..overlays.overlay_line_vert_count, 0..1);
                }
            }
            if overlays.overlay_point_vert_count > 0 {
                if let Some(ref vbo) = self.overlay_points_vbo.buf {
                    pass.set_pipeline(&self.pipelines.point_overlay);
                    pass.set_bind_group(0, &self.overlay_top_bg, &[]);
                    pass.set_vertex_buffer(0, vbo.slice(..overlay_point_bytes.len() as u64));
                    pass.draw(0..overlays.overlay_point_vert_count, 0..1);
                }
            }
        }

        // 6. Copy resolved BGRA8 color texture into the chosen staging slot and arm async map.
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &targets.resolve_color,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &targets.readback_slots[slot_idx].buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(targets.readback_bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );

        self.queue.submit(Some(encoder.finish()));

        let seq = self.next_frame_seq;
        self.next_frame_seq = self.next_frame_seq.wrapping_add(1).max(1);
        self.stats.frames_submitted += 1;

        let targets_mut = self.targets.as_mut().expect("FrameTargets initialized");
        let slot = &mut targets_mut.readback_slots[slot_idx];
        let (tx, rx) = mpsc::channel();
        slot.buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        slot.state = ReadbackState::Pending(rx);
        slot.frame_seq = seq;

        self.draw_batches_scratch = draw_batches;
        self.emissive_batches_scratch = emissive_batches;
        Ok(())
    }
}

impl Drop for GpuViewport {
    fn drop(&mut self) {
        let _ = self.drain_and_discard_pending_slots();
    }
}

fn create_uniform_buf(device: &wgpu::Device, label: &str, size: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16) as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn ensure_ubo_pool(device: &wgpu::Device, pool: &mut Vec<wgpu::Buffer>, needed: usize, label: &str, size: usize) {
    while pool.len() < needed {
        pool.push(create_uniform_buf(device, label, size));
    }
}

fn single_ubo_bg(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, ubo: &wgpu::Buffer) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg_ubo"),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: ubo.as_entire_binding(),
        }],
    })
}

fn tex_sample_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    ubo: &wgpu::Buffer,
    sampler: &wgpu::Sampler,
    view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg_tex_sample"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ubo.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(view),
            },
        ],
    })
}

fn content_digest_128(bytes: &[u8]) -> u128 {
    let mut h1: u64 = 0xcbf29ce484222325 ^ (bytes.len() as u64);
    let mut h2: u64 = 0x84222325cbf29ce4 ^ ((bytes.len() as u64).rotate_left(32));
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let word = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        h1 = (h1 ^ word).wrapping_mul(0x100000001b3);
        h2 = (h2 ^ word.rotate_left(17)).wrapping_mul(0x9e3779b185ebca87);
    }
    for &b in chunks.remainder() {
        h1 = (h1 ^ (b as u64)).wrapping_mul(0x100000001b3);
        h2 = (h2 ^ ((b as u64) << 7)).wrapping_mul(0x9e3779b185ebca87);
    }
    ((h1 as u128) << 64) | (h2 as u128)
}

fn float_slice_bytes<'a>(ptr: *const f32, vert_count: u32, floats_per_vert: usize) -> &'a [u8] {
    if ptr.is_null() || vert_count == 0 {
        return &[];
    }
    let float_count = (vert_count as usize) * floats_per_vert;
    let floats = unsafe { std::slice::from_raw_parts(ptr, float_count) };
    bytemuck::cast_slice(floats)
}

/// How a shader reads a colour texture: `0` there is none, `1` it returns sRGB numbers, `2` it returns linear light.
fn colour_flag(entry: Option<&GpuTextureEntry>) -> i32 {
    entry.map_or(0, |e| if e.texture.format().is_srgb() { 2 } else { 1 })
}

/// Full mip chain length down to 1x1.
fn mip_level_count_for(width: u32, height: u32) -> u32 {
    32 - width.max(height).max(1).leading_zeros()
}

#[inline(always)]
fn has_non_black_rgb_chunk(pixels: &[u32]) -> bool {
    let mut chunks = pixels.chunks_exact(8);
    for c in &mut chunks {
        let or_all = c[0] | c[1] | c[2] | c[3] | c[4] | c[5] | c[6] | c[7];
        if (or_all & 0x00FF_FFFF) != 0 {
            return true;
        }
    }
    chunks.remainder().iter().any(|&p| (p & 0x00FF_FFFF) != 0)
}

fn has_non_black_rgb_slice(pixels: &[u32]) -> bool {
    if pixels.len() < PARALLEL_MIP_TEXELS {
        return has_non_black_rgb_chunk(pixels);
    }
    use std::sync::atomic::{AtomicBool, Ordering};
    let found = AtomicBool::new(false);
    dittomesh_core::pool::parallel_for(pixels.len(), 16_384, |beg, end| {
        if found.load(Ordering::Relaxed) {
            return;
        }
        let mut pos = beg;
        while pos < end {
            let step_end = (pos + 4096).min(end);
            if has_non_black_rgb_chunk(&pixels[pos..step_end]) {
                found.store(true, Ordering::Relaxed);
                return;
            }
            if found.load(Ordering::Relaxed) {
                return;
            }
            pos = step_end;
        }
    });
    found.load(Ordering::Relaxed)
}

#[inline(always)]
fn scan_texture_flags_chunk(pixels: &[u32], first: u32) -> (bool, bool) {
    let mut non_black = false;
    let mut uniform = true;
    let mut chunks = pixels.chunks_exact(8);
    for c in &mut chunks {
        let or_all = c[0] | c[1] | c[2] | c[3] | c[4] | c[5] | c[6] | c[7];
        if (or_all & 0x00FF_FFFF) != 0 {
            non_black = true;
        }
        if uniform {
            let diff = (c[0] ^ first)
                | (c[1] ^ first)
                | (c[2] ^ first)
                | (c[3] ^ first)
                | (c[4] ^ first)
                | (c[5] ^ first)
                | (c[6] ^ first)
                | (c[7] ^ first);
            if diff != 0 {
                uniform = false;
            }
        }
        if non_black && !uniform {
            return (true, false);
        }
    }
    for &p in chunks.remainder() {
        if (p & 0x00FF_FFFF) != 0 {
            non_black = true;
        }
        if p != first {
            uniform = false;
        }
    }
    (non_black, uniform)
}

/// Returns `(has_non_black_rgb, is_uniform)` in a single early-exiting pass.
/// Non-uniform textured maps return `(true, false)` within the first 64 pixels.
fn scan_texture_flags(pixels: &[u32]) -> (bool, bool) {
    let Some(&first) = pixels.first() else {
        return (false, true);
    };
    let first_non_black = (first & 0x00FF_FFFF) != 0;
    if pixels.len() < PARALLEL_MIP_TEXELS {
        let (nb, uni) = scan_texture_flags_chunk(pixels, first);
        return (first_non_black || nb, uni);
    }
    let probe_len = 64.min(pixels.len());
    let (probe_nb, probe_uni) = scan_texture_flags_chunk(&pixels[..probe_len], first);
    if (first_non_black || probe_nb) && !probe_uni {
        return (true, false);
    }
    use std::sync::atomic::{AtomicBool, Ordering};
    let found_nb = AtomicBool::new(first_non_black || probe_nb);
    let found_diff = AtomicBool::new(!probe_uni);
    let rest = &pixels[probe_len..];
    dittomesh_core::pool::parallel_for(rest.len(), 16_384, |beg, end| {
        let mut pos = beg;
        while pos < end {
            let nb_done = found_nb.load(Ordering::Relaxed);
            let diff_done = found_diff.load(Ordering::Relaxed);
            if nb_done && diff_done {
                return;
            }
            let step_end = (pos + 4096).min(end);
            let slice = &rest[pos..step_end];
            if nb_done {
                let mut chunks = slice.chunks_exact(8);
                for c in &mut chunks {
                    let diff = (c[0] ^ first)
                        | (c[1] ^ first)
                        | (c[2] ^ first)
                        | (c[3] ^ first)
                        | (c[4] ^ first)
                        | (c[5] ^ first)
                        | (c[6] ^ first)
                        | (c[7] ^ first);
                    if diff != 0 {
                        found_diff.store(true, Ordering::Relaxed);
                        return;
                    }
                }
                if chunks.remainder().iter().any(|&p| p != first) {
                    found_diff.store(true, Ordering::Relaxed);
                    return;
                }
            } else if diff_done {
                if has_non_black_rgb_chunk(slice) {
                    found_nb.store(true, Ordering::Relaxed);
                    return;
                }
            } else {
                let (nb, uni) = scan_texture_flags_chunk(slice, first);
                if nb {
                    found_nb.store(true, Ordering::Relaxed);
                }
                if !uni {
                    found_diff.store(true, Ordering::Relaxed);
                }
            }
            pos = step_end;
        }
    });
    (found_nb.load(Ordering::Relaxed), !found_diff.load(Ordering::Relaxed))
}

#[inline(always)]
fn avg4_argb(p0: u32, p1: u32, p2: u32, p3: u32) -> u32 {
    let rb = ((p0 & 0x00FF_00FF)
        + (p1 & 0x00FF_00FF)
        + (p2 & 0x00FF_00FF)
        + (p3 & 0x00FF_00FF)
        + 0x0002_0002)
        >> 2;
    let ag = (((p0 >> 8) & 0x00FF_00FF)
        + ((p1 >> 8) & 0x00FF_00FF)
        + ((p2 >> 8) & 0x00FF_00FF)
        + ((p3 >> 8) & 0x00FF_00FF)
        + 0x0002_0002)
        >> 2;
    (rb & 0x00FF_00FF) | ((ag & 0x00FF_00FF) << 8)
}

const LIGHT_STEPS: usize = 4096;

/// sRGB byte to linear light in 16 bits, and the way back from a 12 bit mean.
struct LightTables {
    to_linear: [u16; 256],
    to_srgb: [u8; LIGHT_STEPS],
}

fn light_tables() -> &'static LightTables {
    static TABLES: LazyLock<LightTables> = LazyLock::new(|| {
        let to_linear = |c: f32| if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
        let to_srgb = |c: f32| if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
        LightTables {
            to_linear: std::array::from_fn(|i| (to_linear(i as f32 / 255.0) * 65535.0).round() as u16),
            to_srgb: std::array::from_fn(|i| (to_srgb((i as f32 + 0.5) / LIGHT_STEPS as f32) * 255.0).round() as u8),
        }
    });
    &TABLES
}

/// The mean of four sRGB colours as light. Averaging the stored numbers would darken fine contrast at a distance.
#[inline(always)]
fn avg4_srgb(t: &LightTables, p0: u32, p1: u32, p2: u32, p3: u32) -> u32 {
    if p0 == p1 && p0 == p2 && p0 == p3 {
        return p0;
    }
    let light = |shift: u32| {
        let lin = |p: u32| u32::from(t.to_linear[((p >> shift) & 0xFF) as usize]);
        u32::from(t.to_srgb[((lin(p0) + lin(p1) + lin(p2) + lin(p3)) >> 6) as usize]) << shift
    };
    let alpha = ((p0 >> 24) + (p1 >> 24) + (p2 >> 24) + (p3 >> 24) + 2) >> 2;
    (alpha << 24) | light(16) | light(8) | light(0)
}

/// How four texels become one in the next smaller level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Averaging {
    /// The mean of the stored numbers, for data such as roughness or normals.
    Plain,
    /// The mean as light, for sRGB colour.
    Light,
}

fn averaging(colour: bool) -> Averaging {
    if colour { Averaging::Light } else { Averaging::Plain }
}

/// Rows of fewer texels than this are not worth handing to other threads.
const PARALLEL_MIP_TEXELS: usize = 1 << 16;

/// A pointer several threads write through, each to its own rows.
#[derive(Clone, Copy)]
struct RowsPtr(*mut u32);
unsafe impl Send for RowsPtr {}
unsafe impl Sync for RowsPtr {}

/// 2x2 box filter from a `(sw, sh)` level into an existing `(dw, dh)` buffer (odd edges clamp).
fn downsample_box_into_argb(src: &[u32], sw: u32, sh: u32, out: &mut [u32], dw: u32, dh: u32, average: Averaging) {
    match average {
        Averaging::Plain => downsample_rows(src, sw, sh, out, dw, dh, avg4_argb),
        Averaging::Light => {
            let t = light_tables();
            downsample_rows(src, sw, sh, out, dw, dh, |a, b, c, d| avg4_srgb(t, a, b, c, d));
        }
    }
}

#[inline(always)]
fn downsample_rows<F>(src: &[u32], sw: u32, sh: u32, out: &mut [u32], dw: u32, dh: u32, average: F)
where
    F: Fn(u32, u32, u32, u32) -> u32 + Sync,
{
    let sw_u = sw as usize;
    let dw_u = dw as usize;
    assert!(out.len() >= dw_u * dh as usize && src.len() >= sw_u * sh as usize);
    let out_ptr = RowsPtr(out.as_mut_ptr());
    let rows_per_chunk = (PARALLEL_MIP_TEXELS / dw_u.max(1)).max(1);
    dittomesh_core::pool::parallel_for(dh as usize, rows_per_chunk, |row_start, row_end| {
        let out_ptr = out_ptr;
        for y in row_start as u32..row_end as u32 {
            let r0 = ((y * 2).min(sh - 1) as usize) * sw_u;
            let r1 = ((y * 2 + 1).min(sh - 1) as usize) * sw_u;
            // Each thread gets its own rows, so the row slices never overlap.
            let row = unsafe { std::slice::from_raw_parts_mut(out_ptr.0.add((y as usize) * dw_u), dw_u) };
            if dw_u * 2 <= sw_u {
                // Whole pairs: no clamping, and the compiler drops the bounds checks.
                let (top, bottom) = (&src[r0..r0 + dw_u * 2], &src[r1..r1 + dw_u * 2]);
                for (texel, (a, b)) in row.iter_mut().zip(top.chunks_exact(2).zip(bottom.chunks_exact(2))) {
                    *texel = average(a[0], a[1], b[0], b[1]);
                }
                continue;
            }
            for (x, texel) in row.iter_mut().enumerate() {
                let x0 = (x * 2).min(sw_u - 1);
                let x1 = (x * 2 + 1).min(sw_u - 1);
                *texel = average(src[r0 + x0], src[r0 + x1], src[r1 + x0], src[r1 + x1]);
            }
        }
    });
}

/// 2x2 box filter from a `(sw, sh)` level into the next `(dw, dh)` level (odd edges clamp).
fn downsample_box_argb(src: &[u32], sw: u32, sh: u32, dw: u32, dh: u32, average: Averaging) -> Vec<u32> {
    let mut out = vec![0u32; (dw as usize) * (dh as usize)];
    downsample_box_into_argb(src, sw, sh, &mut out, dw, dh, average);
    out
}

/// Coalesces `[x0, y0, x1, y1]` mip-level dirty rects: collapses small or tightly clustered sets
/// into a single bbox (`<= 4096` px or `bbox_area <= 1.5 * sum_area`) and merges overlapping/adjacent pairs.
fn coalesce_mip_rects(rects: &mut Vec<[u32; 4]>) {
    if rects.len() <= 1 {
        return;
    }
    let mut bx0 = u32::MAX;
    let mut by0 = u32::MAX;
    let mut bx1 = 0u32;
    let mut by1 = 0u32;
    let mut area_sum = 0u64;
    for &[x0, y0, x1, y1] in rects.iter() {
        bx0 = bx0.min(x0);
        by0 = by0.min(y0);
        bx1 = bx1.max(x1);
        by1 = by1.max(y1);
        area_sum += (x1 - x0) as u64 * (y1 - y0) as u64;
    }
    let bbox_area = (bx1 - bx0) as u64 * (by1 - by0) as u64;
    if bbox_area <= 4096 || bbox_area * 2 <= area_sum * 3 {
        rects.clear();
        rects.push([bx0, by0, bx1, by1]);
        return;
    }
    // Fixed-point merge of overlapping or edge-touching rects so mip texels are never uploaded twice.
    let mut changed = true;
    while changed && rects.len() > 1 {
        changed = false;
        let mut i = 0usize;
        while i < rects.len() {
            let mut j = i + 1;
            while j < rects.len() {
                let a = rects[i];
                let b = rects[j];
                let overlap_or_touch = a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3];
                if overlap_or_touch {
                    let u = [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])];
                    let ua = (u[2] - u[0]) as u64 * (u[3] - u[1]) as u64;
                    let aa = (a[2] - a[0]) as u64 * (a[3] - a[1]) as u64;
                    let ba = (b[2] - b[0]) as u64 * (b[3] - b[1]) as u64;
                    if ua <= (aa + ba) * 3 / 2 {
                        rects[i] = u;
                        rects.swap_remove(j);
                        changed = true;
                        continue;
                    }
                }
                j += 1;
            }
            i += 1;
        }
    }
}

/// Incrementally updates full-width rows `y0..y1` of mip `(dw, dh)` directly in place with zero scratch copy.
#[allow(clippy::too_many_arguments)]
fn downsample_box_band_argb(
    src: &[u32],
    sw: u32,
    sh: u32,
    dst: &mut [u32],
    dw: u32,
    dh: u32,
    y0: u32,
    y1: u32,
    average: Averaging,
) {
    match average {
        Averaging::Plain => downsample_band_rows(src, sw, sh, dst, dw, dh, y0, y1, avg4_argb),
        Averaging::Light => {
            let t = light_tables();
            downsample_band_rows(src, sw, sh, dst, dw, dh, y0, y1, |a, b, c, d| avg4_srgb(t, a, b, c, d));
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn downsample_band_rows<F>(
    src: &[u32],
    sw: u32,
    sh: u32,
    dst: &mut [u32],
    dw: u32,
    dh: u32,
    y0: u32,
    y1: u32,
    average: F,
) where
    F: Fn(u32, u32, u32, u32) -> u32 + Sync,
{
    let (sw_u, dw_u) = (sw as usize, dw as usize);
    let band_h = (y1 - y0) as usize;
    assert!(y1 <= dh && dst.len() >= dw_u * dh as usize && src.len() >= sw_u * sh as usize);
    let dst_ptr = RowsPtr(dst.as_mut_ptr());
    let rows_per_chunk = (PARALLEL_MIP_TEXELS / dw_u.max(1)).max(1);
    dittomesh_core::pool::parallel_for(band_h, rows_per_chunk, |row_start, row_end| {
        let dst_ptr = dst_ptr;
        for row in row_start..row_end {
            let y = y0 as usize + row;
            let r0 = (y * 2).min(sh as usize - 1) * sw_u;
            let r1 = (y * 2 + 1).min(sh as usize - 1) * sw_u;
            // Each thread gets its own rows of the level.
            let level_row = unsafe { std::slice::from_raw_parts_mut(dst_ptr.0.add(y * dw_u), dw_u) };
            if dw_u * 2 <= sw_u {
                let (top, bottom) = (&src[r0..r0 + dw_u * 2], &src[r1..r1 + dw_u * 2]);
                for (texel, (a, b)) in level_row.iter_mut().zip(top.chunks_exact(2).zip(bottom.chunks_exact(2))) {
                    *texel = average(a[0], a[1], b[0], b[1]);
                }
                continue;
            }
            for (x, texel) in level_row.iter_mut().enumerate() {
                let sx0 = (x * 2).min(sw_u - 1);
                let sx1 = (x * 2 + 1).min(sw_u - 1);
                *texel = average(src[r0 + sx0], src[r0 + sx1], src[r1 + sx0], src[r1 + sx1]);
            }
        }
    });
}

/// Incrementally updates `rect` of mip `(dw, dh)` from the previous mip `(sw, sh)` using a 2x2 box filter
/// (strictly 4 source texel reads per dirty output texel — O(dirty_rect) across the entire mip chain, zero u32 overflow).
#[allow(clippy::too_many_arguments)]
fn downsample_box_region_argb(
    src: &[u32],
    sw: u32,
    sh: u32,
    dst: &mut [u32],
    dw: u32,
    dh: u32,
    rect: [u32; 4],
    packed_out: &mut Vec<u32>,
    average: Averaging,
) -> usize {
    match average {
        Averaging::Plain => downsample_region_rows(src, sw, sh, dst, dw, dh, rect, packed_out, avg4_argb),
        Averaging::Light => {
            let t = light_tables();
            downsample_region_rows(src, sw, sh, dst, dw, dh, rect, packed_out, |a, b, c, d| avg4_srgb(t, a, b, c, d))
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn downsample_region_rows<F>(
    src: &[u32],
    sw: u32,
    sh: u32,
    dst: &mut [u32],
    dw: u32,
    dh: u32,
    rect: [u32; 4],
    packed_out: &mut Vec<u32>,
    average: F,
) -> usize
where
    F: Fn(u32, u32, u32, u32) -> u32 + Sync,
{
    let [x0, y0, x1, y1] = rect;
    let (rect_w, rect_h) = ((x1 - x0) as usize, (y1 - y0) as usize);
    let out_len = rect_w * rect_h;
    packed_out.resize(out_len, 0);
    let (sw_u, dw_u) = (sw as usize, dw as usize);
    assert!(x1 <= dw && y1 <= dh && dst.len() >= dw_u * dh as usize && src.len() >= sw_u * sh as usize);
    let (dst_ptr, packed_ptr) = (RowsPtr(dst.as_mut_ptr()), RowsPtr(packed_out.as_mut_ptr()));
    let rows_per_chunk = (PARALLEL_MIP_TEXELS / rect_w.max(1)).max(1);
    dittomesh_core::pool::parallel_for(rect_h, rows_per_chunk, |row_start, row_end| {
        let (dst_ptr, packed_ptr) = (dst_ptr, packed_ptr);
        for row in row_start..row_end {
            let y = y0 as usize + row;
            let r0 = (y * 2).min(sh as usize - 1) * sw_u;
            let r1 = (y * 2 + 1).min(sh as usize - 1) * sw_u;
            // Each thread gets its own rows of the level and of the packed copy.
            let (level_row, packed_row) = unsafe {
                (
                    std::slice::from_raw_parts_mut(dst_ptr.0.add(y * dw_u + x0 as usize), rect_w),
                    std::slice::from_raw_parts_mut(packed_ptr.0.add(row * rect_w), rect_w),
                )
            };
            if x1 as usize * 2 <= sw_u {
                // Whole pairs: no clamping, and the compiler drops the bounds checks.
                let first = x0 as usize * 2;
                let (top, bottom) = (&src[r0 + first..r0 + first + rect_w * 2], &src[r1 + first..r1 + first + rect_w * 2]);
                let pairs = top.chunks_exact(2).zip(bottom.chunks_exact(2));
                for ((level_texel, packed_texel), (a, b)) in level_row.iter_mut().zip(packed_row.iter_mut()).zip(pairs) {
                    let px = average(a[0], a[1], b[0], b[1]);
                    *level_texel = px;
                    *packed_texel = px;
                }
                continue;
            }
            for (i, (level_texel, packed_texel)) in level_row.iter_mut().zip(packed_row.iter_mut()).enumerate() {
                let x = x0 as usize + i;
                let sx0 = (x * 2).min(sw_u - 1);
                let sx1 = (x * 2 + 1).min(sw_u - 1);
                let px = average(src[r0 + sx0], src[r0 + sx1], src[r1 + sx0], src[r1 + sx1]);
                *level_texel = px;
                *packed_texel = px;
            }
        }
    });
    out_len * 4
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn swar_avg4_argb_matches_scalar_reference() {
        let scalar = |p0: u32, p1: u32, p2: u32, p3: u32| {
            let a = ((p0 >> 24) + (p1 >> 24) + (p2 >> 24) + (p3 >> 24) + 2) >> 2;
            let r = (((p0 >> 16) & 0xFF) + ((p1 >> 16) & 0xFF) + ((p2 >> 16) & 0xFF) + ((p3 >> 16) & 0xFF) + 2) >> 2;
            let g = (((p0 >> 8) & 0xFF) + ((p1 >> 8) & 0xFF) + ((p2 >> 8) & 0xFF) + ((p3 >> 8) & 0xFF) + 2) >> 2;
            let b = ((p0 & 0xFF) + (p1 & 0xFF) + (p2 & 0xFF) + (p3 & 0xFF) + 2) >> 2;
            (a << 24) | (r << 16) | (g << 8) | b
        };
        let edges = [0u32, 0xFFFF_FFFF, 0x00FF_00FF, 0xFF00_FF00, 0x0101_0101, 0xFEFE_FEFE, 0x807F_01FF];
        for &a in &edges {
            for &b in &edges {
                for &c in &edges {
                    for &d in &edges {
                        assert_eq!(avg4_argb(a, b, c, d), scalar(a, b, c, d));
                    }
                }
            }
        }
        let mut s = 0x1234_5678u32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        for _ in 0..10_000 {
            let (a, b, c, d) = (next(), next(), next(), next());
            assert_eq!(avg4_argb(a, b, c, d), scalar(a, b, c, d));
        }
    }

    #[test]
    fn has_non_black_rgb_slice_detects_single_rgb_pixel_and_ignores_alpha() {
        assert!(!has_non_black_rgb_slice(&[]));
        assert!(!has_non_black_rgb_slice(&[0xFF00_0000; 13]));
        let mut small = vec![0xFF00_0000u32; 13];
        small[12] = 0xFF00_0001;
        assert!(has_non_black_rgb_slice(&small));

        let mut large = vec![0xFF00_0000u32; PARALLEL_MIP_TEXELS + 123];
        assert!(!has_non_black_rgb_slice(&large));
        large[PARALLEL_MIP_TEXELS + 122] = 0x0001_0000;
        assert!(has_non_black_rgb_slice(&large));
        large.fill(0xFF00_0000);
        large[0] = 0xFF00_0100;
        assert!(has_non_black_rgb_slice(&large));
    }

    #[test]
    fn scan_texture_flags_and_band_downsample_match_reference() {
        assert_eq!(scan_texture_flags(&[]), (false, true));
        assert_eq!(scan_texture_flags(&[0xFF00_0000; 17]), (false, true));
        assert_eq!(scan_texture_flags(&[0xFF80_80FF; 17]), (true, true));
        let mut mixed = vec![0xFF00_0000u32; PARALLEL_MIP_TEXELS + 257];
        assert_eq!(scan_texture_flags(&mixed), (false, true));
        mixed[PARALLEL_MIP_TEXELS + 256] = 0x7F00_0000;
        assert_eq!(scan_texture_flags(&mixed), (false, false));
        mixed[PARALLEL_MIP_TEXELS + 100] = 0xFF00_0001;
        assert_eq!(scan_texture_flags(&mixed), (true, false));

        let mut uni_non_black = vec![0xFF80_80FFu32; PARALLEL_MIP_TEXELS + 13];
        assert_eq!(scan_texture_flags(&uni_non_black), (true, true));
        uni_non_black[PARALLEL_MIP_TEXELS + 12] = 0xFF80_80FE;
        assert_eq!(scan_texture_flags(&uni_non_black), (true, false));

        for (sw, sh) in [(601u32, 523u32), (256, 128), (3, 1)] {
            let src: Vec<u32> = (0..sw * sh).map(|i| i.wrapping_mul(2_654_435_761) ^ (i << 7)).collect();
            let (dw, dh) = ((sw / 2).max(1), (sh / 2).max(1));
            for average in [Averaging::Plain, Averaging::Light] {
                let expected = downsample_box_argb(&src, sw, sh, dw, dh, average);
                let mut band_out = vec![0u32; (dw * dh) as usize];
                let mid = (dh / 2).max(1);
                downsample_box_band_argb(&src, sw, sh, &mut band_out, dw, dh, 0, mid, average);
                if mid < dh {
                    downsample_box_band_argb(&src, sw, sh, &mut band_out, dw, dh, mid, dh, average);
                }
                assert_eq!(band_out, expected, "band {sw}x{sh} {average:?}");
            }
        }
    }

    #[test]
    fn mip_levels_built_across_threads_match_a_plain_loop_for_odd_and_even_sizes() {
        let t = light_tables();
        for (sw, sh) in [(601u32, 523u32), (1024, 512), (3, 1), (1, 1)] {
            let src: Vec<u32> = (0..sw * sh).map(|i| i.wrapping_mul(2_654_435_761) ^ (i << 7)).collect();
            let (dw, dh) = ((sw / 2).max(1), (sh / 2).max(1));
            for average in [Averaging::Plain, Averaging::Light] {
                let mut expected = vec![0u32; (dw * dh) as usize];
                for y in 0..dh {
                    for x in 0..dw {
                        let at = |dx: u32, dy: u32| src[(((y * 2 + dy).min(sh - 1)) * sw + (x * 2 + dx).min(sw - 1)) as usize];
                        let four = (at(0, 0), at(1, 0), at(0, 1), at(1, 1));
                        expected[(y * dw + x) as usize] = match average {
                            Averaging::Plain => avg4_argb(four.0, four.1, four.2, four.3),
                            Averaging::Light => avg4_srgb(t, four.0, four.1, four.2, four.3),
                        };
                    }
                }
                assert_eq!(downsample_box_argb(&src, sw, sh, dw, dh, average), expected, "{sw}x{sh} {average:?}");

                let mut level = vec![0u32; (dw * dh) as usize];
                let mut packed = Vec::new();
                let bytes = downsample_box_region_argb(&src, sw, sh, &mut level, dw, dh, [0, 0, dw, dh], &mut packed, average);
                assert_eq!(bytes, (dw * dh * 4) as usize);
                assert_eq!(level, expected, "region {sw}x{sh} {average:?}");
                assert_eq!(packed, expected, "packed {sw}x{sh} {average:?}");
            }
        }
    }

    #[test]
    fn mip_chain_box_filters_and_partial_region_matches_full_chain() {
        assert_eq!(mip_level_count_for(1, 1), 1);
        assert_eq!(mip_level_count_for(2048, 2048), 12);
        assert_eq!(mip_level_count_for(1024, 256), 11);
        let (w, h) = (16u32, 16u32);
        let mut px: Vec<u32> = (0..w * h).map(|i| if (i % w) < w / 2 { 0xFF00_0000 } else { 0xFFFF_FFFF }).collect();
        let mut l1 = downsample_box_argb(&px, w, h, 8, 8, Averaging::Plain);
        assert_eq!(l1[3] & 0xFF, 0x00);
        assert_eq!(l1[4] & 0xFF, 0xFF);
        let mut l2 = downsample_box_argb(&l1, 8, 8, 4, 4, Averaging::Plain);
        let mut l3 = downsample_box_argb(&l2, 4, 4, 2, 2, Averaging::Plain);
        let mut l4 = downsample_box_argb(&l3, 2, 2, 1, 1, Averaging::Plain);

        // Mutate a 4x4 sub-rect and verify incremental cascading matches a fresh full-chain downsample bit-for-bit.
        for y in 4..8 {
            for x in 4..8 {
                px[(y * w + x) as usize] = 0xFF40_80C0;
            }
        }
        let mut scratch = Vec::new();
        downsample_box_region_argb(&px, w, h, &mut l1, 8, 8, [2, 2, 4, 4], &mut scratch, Averaging::Plain);
        downsample_box_region_argb(&l1, 8, 8, &mut l2, 4, 4, [1, 1, 2, 2], &mut scratch, Averaging::Plain);
        downsample_box_region_argb(&l2, 4, 4, &mut l3, 2, 2, [0, 0, 1, 1], &mut scratch, Averaging::Plain);
        downsample_box_region_argb(&l3, 2, 2, &mut l4, 1, 1, [0, 0, 1, 1], &mut scratch, Averaging::Plain);

        let f1 = downsample_box_argb(&px, w, h, 8, 8, Averaging::Plain);
        let f2 = downsample_box_argb(&f1, 8, 8, 4, 4, Averaging::Plain);
        let f3 = downsample_box_argb(&f2, 4, 4, 2, 2, Averaging::Plain);
        let f4 = downsample_box_argb(&f3, 2, 2, 1, 1, Averaging::Plain);
        assert_eq!(l1, f1);
        assert_eq!(l2, f2);
        assert_eq!(l3, f3);
        assert_eq!(l4, f4);

        // Verify O(dirty_rect) work bound on 2048x2048 for a 32x32 brush dab across all 11 mip levels:
        // total texel reads must stay under 2,000 (instead of ~6,000,000 from full-base block averaging).
        let (bw, bh) = (2048u32, 2048u32);
        let base = vec![0xFF80_8080u32; (bw * bh) as usize];
        let mut mips: Vec<Vec<u32>> = Vec::new();
        let (mut pw, mut ph) = (bw, bh);
        for _ in 1..mip_level_count_for(bw, bh) {
            pw = (pw / 2).max(1);
            ph = (ph / 2).max(1);
            mips.push(vec![0xFF80_8080u32; (pw * ph) as usize]);
        }
        let mut total_reads = 0usize;
        let (mut cw, mut ch) = (bw, bh);
        let (mut rx0, mut ry0, mut rx1, mut ry1) = (512u32, 512u32, 544u32, 544u32);
        for level in 1..mip_level_count_for(bw, bh) {
            let lw = (cw / 2).max(1);
            let lh = (ch / 2).max(1);
            let lx0 = (rx0 / 2).min(lw - 1);
            let ly0 = (ry0 / 2).min(lh - 1);
            let lx1 = ((rx1 - 1) / 2).min(lw - 1) + 1;
            let ly1 = ((ry1 - 1) / 2).min(lh - 1) + 1;
            let dst_idx = (level - 1) as usize;
            let (s, d): (&[u32], &mut [u32]) = if level == 1 {
                (&base, &mut mips[0])
            } else {
                let (h_part, t_part) = mips.split_at_mut(dst_idx);
                (&h_part[dst_idx - 1], &mut t_part[0])
            };
            total_reads += downsample_box_region_argb(s, cw, ch, d, lw, lh, [lx0, ly0, lx1, ly1], &mut scratch, Averaging::Plain);
            cw = lw;
            ch = lh;
            rx0 = lx0;
            ry0 = ly0;
            rx1 = lx1;
            ry1 = ly1;
        }
        assert!(
            total_reads < 2_000,
            "32x32 dirty rect mip cascade on 2048x2048 must stay O(dirty_rect) (<2000 reads), got {total_reads}"
        );
    }

    #[test]
    fn upload_texture_rect_edge_cases_1px_rows_and_corners_never_panic() {
        let Ok(mut gpu) = GpuViewport::new() else {
            return;
        };
        let (w, h) = (512u32, 512u32);
        let px = vec![0xFF80_8080u32; (w * h) as usize];
        assert!(gpu.upload_texture_bgra(9001, w, h, &px, 1));
        assert!(gpu.upload_texture_rect_bgra(9001, w, h, 0, 0, 1, 1, &px, 2));
        assert!(gpu.upload_texture_rect_bgra(9001, w, h, 10, 20, 64, 1, &px, 3));
        assert!(gpu.upload_texture_rect_bgra(9001, w, h, w - 1, h - 1, 1, 1, &px, 4));
        assert!(gpu.upload_texture_rect_bgra(9001, w, h, 0, h - 1, w, 1, &px, 5));
        assert!(gpu.upload_texture_rect_bgra(9001, w, h, w - 1, 0, 1, h, &px, 6));
    }

    /// Renders a plane at `size`, or at `size * scale` and averaged down as light.
    fn render_plane(gpu: &mut GpuViewport, slot: &GpuMaterialSlot, size: u32, scale: u32) -> Vec<[f32; 3]> {
        let mut scene = Scene::new();
        let pos = [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0f32];
        let mut plane = dittomesh_core::Mesh::from_triangles("Plane", &pos, &[0, 1, 2, 0, 2, 3]);
        let uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0f32]];
        let key = (dittomesh_core::attr::AttrDomain::Vertex, dittomesh_core::attr::semantic::UV0.to_string());
        plane.attrs.columns.insert(key, dittomesh_core::attr::AttrColumn::Vec2(uvs));
        let id = scene.add_mesh(plane);
        let side = size * scale;
        let desc = test_frame_desc(side, side, [0.25, 0.35, 1.1]);
        let draw = [GpuMeshDraw { mesh_id: id, selected: 0, opacity: 1.0, slots_ptr: slot, slot_count: 1, _pad: 0 }];
        let mut out = vec![0u8; (side * side * 4) as usize];
        gpu.render_frame(&mut scene, &desc, &draw, &GpuOverlayDesc::default(), &mut out).unwrap();
        gpu.remove_mesh(id);
        let linear = |c: u8| {
            let c = c as f32 / 255.0;
            if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
        };
        let mut small = vec![[0.0f32; 3]; (size * size) as usize];
        for y in 0..side {
            for x in 0..side {
                let texel = ((y * side + x) * 4) as usize;
                let sum = &mut small[((y / scale) * size + x / scale) as usize];
                for k in 0..3 {
                    sum[k] += linear(out[texel + k]) / (scale * scale) as f32;
                }
            }
        }
        small
    }

    /// Mean light of the middle of the picture, small and scaled down from a large one.
    fn small_and_reference(gpu: &mut GpuViewport, slot: &GpuMaterialSlot) -> (f32, f32) {
        let size = 48u32;
        let middle = |image: Vec<[f32; 3]>| {
            let (mut sum, mut count) = (0.0f32, 0.0f32);
            for y in size / 4..size * 3 / 4 {
                for x in size / 4..size * 3 / 4 {
                    sum += image[(y * size + x) as usize].iter().sum::<f32>() / 3.0;
                    count += 1.0;
                }
            }
            sum / count
        };
        (middle(render_plane(gpu, slot, size, 1)), middle(render_plane(gpu, slot, size, 24)))
    }

    #[test]
    fn fine_colour_contrast_keeps_its_brightness_at_a_distance() {
        let Ok(mut gpu) = GpuViewport::new() else {
            return;
        };
        let tex = 512u32;
        let checks: Vec<u32> = (0..tex * tex).map(|i| if (i % tex + i / tex) % 2 == 0 { 0xFFE6_E6E6 } else { 0xFF10_1010 }).collect();
        gpu.mark_colour_texture(301);
        assert!(gpu.upload_texture_bgra(301, tex, tex, &checks, 1));
        let slot = GpuMaterialSlot { base_tex_key: 301, udim_cols: 1, udim_rows: 1, ..Default::default() };
        let (small, reference) = small_and_reference(&mut gpu, &slot);
        assert!((small / reference - 1.0).abs() < 0.03, "small {small}, reference {reference}");
    }

    #[test]
    fn fine_bumps_look_as_rough_at_a_distance_as_they_are() {
        let Ok(mut gpu) = GpuViewport::new() else {
            return;
        };
        let tex = 2048u32;
        let bumps: Vec<u32> = (0..tex * tex)
            .map(|i| {
                let wave = |at: u32| 0.35 * (at as f32 * std::f32::consts::TAU / 8.0).sin();
                let (x, y) = (wave(i % tex), wave(i / tex));
                let z = (1.0 - x * x - y * y).sqrt();
                let byte = |v: f32| ((v * 0.5 + 0.5) * 255.0).round() as u32;
                0xFF00_0000 | (byte(x) << 16) | (byte(y) << 8) | byte(z)
            })
            .collect();
        let metal = vec![0x80FF_40FFu32; (tex * tex) as usize]; // height 0.5, no occlusion, roughness 0.25, metal
        gpu.mark_colour_texture(311);
        assert!(gpu.upload_texture_bgra(311, tex, tex, &vec![0xFFC0_C0C0; (tex * tex) as usize], 1));
        assert!(gpu.upload_texture_bgra(312, tex, tex, &metal, 1));
        assert!(gpu.upload_texture_bgra(313, tex, tex, &bumps, 1));
        let slot = GpuMaterialSlot {
            base_tex_key: 311,
            aorm_tex_key: 312,
            normal_tex_key: 313,
            udim_cols: 1,
            udim_rows: 1,
            ..Default::default()
        };
        let (small, reference) = small_and_reference(&mut gpu, &slot);
        // A rough metal also reflects light that bounced between its bumps, which the large picture leaves out.
        let ratio = small / reference;
        assert!((0.97..1.12).contains(&ratio), "small {small}, reference {reference}");
    }

    #[test]
    fn upload_texture_rects_bgra_matches_full_mip_chain_bit_for_bit() {
        let Ok(mut gpu) = GpuViewport::new() else {
            return;
        };
        let (w, h) = (512u32, 512u32);
        let mut px: Vec<u32> = (0..(w * h))
            .map(|i| {
                let x = i % w;
                let y = i / w;
                0xFF00_0000 | ((x & 0xFF) << 16) | ((y & 0xFF) << 8) | (((x ^ y) & 0xFF))
            })
            .collect();
        assert!(gpu.upload_texture_bgra(9101, w, h, &px, 1));

        // Mutate 6 disjoint + adjacent 64x64 rects across the 512x512 atlas.
        let rects = [
            [0, 0, 64, 64],
            [64, 0, 64, 64],
            [192, 128, 128, 64],
            [448, 0, 64, 64],
            [0, 448, 64, 64],
            [384, 384, 64, 128],
        ];
        for (ri, &[rx, ry, rw, rh]) in rects.iter().enumerate() {
            let color = 0xFF00_0000
                | (((40 + ri as u32 * 35) & 0xFF) << 16)
                | (((210 - ri as u32 * 25) & 0xFF) << 8)
                | ((90 + ri as u32 * 19) & 0xFF);
            for y in ry..(ry + rh) {
                for x in rx..(rx + rw) {
                    px[(y * w + x) as usize] = color;
                }
            }
        }
        assert!(gpu.upload_texture_rects_bgra(9101, w, h, &rects, &px, 2));
        // Upload exact same final image as a fresh full texture to compare every mip level bit-for-bit.
        assert!(gpu.upload_texture_bgra(9102, w, h, &px, 1));

        let batched = gpu.textures.get(&9101).expect("batched texture");
        let full = gpu.textures.get(&9102).expect("full texture");
        assert_eq!(batched.mip_levels_cpu.len(), full.mip_levels_cpu.len());
        for (lvl, (a, b)) in batched.mip_levels_cpu.iter().zip(full.mip_levels_cpu.iter()).enumerate() {
            assert_eq!(
                a,
                b,
                "Batched upload_texture_rects_bgra mip level {} diverged from full upload_texture_bgra",
                lvl + 1
            );
        }
    }

    #[test]
    fn leaving_sculpt_mode_draws_the_sculpted_mesh() {
        use dittomesh_core::scene::MeshMode;
        use dittomesh_core::{BrushKind, BrushParams};
        let (w, h) = (160u32, 120u32);
        let desc = test_frame_desc(w, h, [0.0, 0.0, 3.0]);
        let draw = |gpu: &mut GpuViewport, scene: &mut Scene, mesh_id: u64| {
            let draws =
                [GpuMeshDraw { mesh_id, selected: 0, opacity: 1.0, slots_ptr: std::ptr::null(), slot_count: 0, _pad: 0 }];
            let mut out = vec![0u8; (w * h * 4) as usize];
            gpu.render_frame(scene, &desc, &draws, &GpuOverlayDesc::default(), &mut out).unwrap();
            out
        };
        let (Ok(mut gpu), Ok(mut fresh)) = (GpuViewport::new(), GpuViewport::new()) else {
            return;
        };
        let mut scene = Scene::new();
        // Without UVs, like an STL file.
        let mesh_id = scene.add_mesh(dittomesh_core::primitives::make_icosphere(1.0, 4));
        let mesh = scene.meshes.get_mut(&mesh_id).unwrap();
        mesh.set_mode(MeshMode::Sculpt);
        mesh.begin_sculpt_stroke(BrushKind::Draw, [0.0, 0.0, 1.0]);
        mesh.sculpt_dab([0.0, 0.0, 1.0], [0.0, 0.0, 1.0], BrushParams { radius: 0.4, strength: 0.5, ..Default::default() });
        mesh.end_sculpt_stroke();
        draw(&mut gpu, &mut scene, mesh_id);
        for mode in [MeshMode::Object, MeshMode::Sculpt] {
            scene.meshes.get_mut(&mesh_id).unwrap().set_mode(mode);
            let picture = draw(&mut gpu, &mut scene, mesh_id);
            fresh.meshes.clear();
            assert!(picture == draw(&mut fresh, &mut scene, mesh_id), "after switching to {mode:?}");
        }
    }

    #[test]
    fn sync_render_frame_after_mixed_ready_and_pending_pipelined_slots_unmaps_both_cleanly() {
        let Ok(mut gpu) = GpuViewport::new() else {
            return;
        };
        let mut scene = Scene::new();
        let mesh_id = scene.add_mesh(dittomesh_core::primitives::make_uv_sphere(1.0, 24, 16));
        let (w, h) = (160u32, 120u32);
        let desc = test_frame_desc(w, h, [0.0, 0.0, 3.0]);
        let draws = [GpuMeshDraw {
            mesh_id,
            selected: 1,
            opacity: 1.0,
            slots_ptr: std::ptr::null(),
            slot_count: 0,
            _pad: 0,
        }];
        let ov = GpuOverlayDesc::default();
        let mut out = vec![0u8; (w * h * 4) as usize];

        // Put slot 0 into Ready (mapped) while slot 1 is still Pending (not yet polled), then call
        // synchronous render_frame() which triggers drain_and_discard_pending_slots().
        gpu.defer_async_poll_for_test = true;
        let w0 = gpu.render_frame_pipelined(&mut scene, &desc, &draws, &ov, &mut out).unwrap();
        assert_eq!(w0, 0);
        // Complete slot 0 on the GPU so slot 0 advances to Ready while slot 1 is newly submitted Pending.
        gpu.device.poll(wgpu::Maintain::Wait);
        gpu.advance_pending_slots().unwrap();
        assert!(gpu.targets.as_ref().unwrap().readback_slots[0].is_ready());
        // Submit into slot 1 without polling so slot 0 stays Ready and slot 1 is Pending.
        gpu.encode_and_submit_to_slot(&mut scene, &desc, &draws, &ov, 1).unwrap();
        assert!(gpu.targets.as_ref().unwrap().readback_slots[0].is_ready());
        assert!(gpu.targets.as_ref().unwrap().readback_slots[1].is_pending());

        // Must unmap BOTH slot 0 (Ready) and slot 1 (Pending) without hitting "Buffer is already mapped".
        gpu.defer_async_poll_for_test = false;
        let synced = gpu.render_frame(&mut scene, &desc, &draws, &ov, &mut out).unwrap();
        assert_eq!(synced, (w * h * 4) as usize);
    }

    #[test]
    fn uniform_structs_are_16_byte_aligned_for_wgsl() {
        assert_eq!(size_of::<BackdropUniforms>(), 32);
        assert_eq!(size_of::<MeshUniforms>(), 160);
        assert_eq!(size_of::<GridUniforms>(), 192);
        assert_eq!(size_of::<OutlineCompUniforms>(), 32);
        assert_eq!(size_of::<OverlayUniforms>(), 96);
        assert_eq!(size_of::<EmissiveUniforms>(), 80);
        assert_eq!(size_of::<crate::resources::BlurUniforms>(), 160);
    }

    #[test]
    fn vulkan_or_metal_renders_lit_sphere_with_zero_top_down_seam() {
        let mut gpu = GpuViewport::new().expect("Expected Vulkan or Metal GPU adapter");
        assert!(
            gpu.backend_name().starts_with("Vulkan") || gpu.backend_name().starts_with("Metal"),
            "Unexpected GPU backend: {}",
            gpu.backend_name()
        );
        let mut scene = Scene::new();
        let sphere_id = scene.add_mesh(dittomesh_core::primitives::make_icosphere(1.2, 3));

        // Perspective matrix looking top-down from (0, 3.0, 0.05) toward origin.
        let (w, h) = (160u32, 160u32);
        let eye = [0.0f32, 3.0, 0.05];
        let view_proj = look_at_persp(eye, [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 1.0);
        let desc = GpuFrameDesc {
            width: w,
            height: h,
            view_proj,
            camera_pos: eye,
            camera_ortho: 0,
            camera_view_dir: [0.0, 0.99986, 0.01666],
            camera_distance: 3.0,
            camera_right: [1.0, 0.0, 0.0],
            grid_minor_step: 1.0,
            camera_up: [0.0, 0.01666, -0.99986],
            grid_fade_radius: 10.0,
            grid_half_size: [0.4142, 0.4142],
            grid_center_xz: [0.0, 0.0],
            shading_mode: 4, // SculptClay
            channel_solo: 0,
            show_grid: 0,
            bloom: 0,
            top_color: [0.07, 0.07, 0.09, 1.0],
            bottom_color: [0.05, 0.05, 0.07, 1.0],
            outline_color: [0.74, 0.69, 0.95, 1.0],
            grid_line_color: [0.5, 0.5, 0.55, 1.0],
            grid_axis_x_color: [0.9, 0.33, 0.3, 1.0],
            grid_axis_z_color: [0.42, 0.61, 0.96, 1.0],
        };
        let draw = GpuMeshDraw {
            mesh_id: sphere_id,
            selected: 1,
            opacity: 1.0,
            slots_ptr: std::ptr::null(),
            slot_count: 0,
            _pad: 0,
        };
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        let written = gpu
            .render_frame(&mut scene, &desc, &[draw], &GpuOverlayDesc::default(), &mut pixels)
            .expect("Vulkan/Metal render_frame failed");
        assert_eq!(written, pixels.len());

        // Center pixel must be lit clay (well above dark backdrop), with smooth gradient (no Circle of Doom).
        let center = ((h / 2) * w + (w / 2)) as usize * 4;
        let center_luma = (pixels[center] as u32 + pixels[center + 1] as u32 + pixels[center + 2] as u32) / 3;
        assert!(center_luma > 80, "Center sphere pixel should be lit clay, got luma={center_luma}");

        let y = (h / 2) as usize;
        let mut max_step = 0i32;
        for x in 48..112 {
            let p0 = (y * (w as usize) + x) * 4;
            let p1 = (y * (w as usize) + x + 1) * 4;
            let l0 = (pixels[p0] as i32 + pixels[p0 + 1] as i32 + pixels[p0 + 2] as i32) / 3;
            let l1 = (pixels[p1] as i32 + pixels[p1 + 1] as i32 + pixels[p1 + 2] as i32) / 3;
            max_step = max_step.max((l1 - l0).abs());
        }
        assert!(max_step < 14, "Top-down SculptClay must shade smoothly without discontinuity (max_step={max_step})");
    }

    #[test]
    fn vulkan_or_metal_sculpt_mask_boundary_has_zero_white_halo() {
        let mut gpu = GpuViewport::new().expect("Expected Vulkan or Metal GPU adapter");
        let mut scene = Scene::new();
        let mut sph = dittomesh_core::primitives::make_icosphere(1.2, 3);
        sph.set_mode(dittomesh_core::MeshMode::Sculpt);
        let vc = sph.geom.vertex_count();
        let sphere_id = scene.add_mesh(sph);

        let (w, h) = (160u32, 160u32);
        let eye = [0.0f32, 0.0, 3.2];
        let view_proj = look_at_persp(eye, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 1.0);
        let desc = GpuFrameDesc {
            width: w,
            height: h,
            view_proj,
            camera_pos: eye,
            camera_ortho: 0,
            camera_view_dir: [0.0, 0.0, 1.0],
            camera_distance: 3.2,
            camera_right: [1.0, 0.0, 0.0],
            grid_minor_step: 1.0,
            camera_up: [0.0, 1.0, 0.0],
            grid_fade_radius: 10.0,
            grid_half_size: [0.4142, 0.4142],
            grid_center_xz: [0.0, 0.0],
            shading_mode: 4, // SculptClay
            channel_solo: 0,
            show_grid: 0,
            bloom: 0,
            top_color: [0.07, 0.07, 0.09, 1.0],
            bottom_color: [0.05, 0.05, 0.07, 1.0],
            outline_color: [0.74, 0.69, 0.95, 1.0],
            grid_line_color: [0.5, 0.5, 0.55, 1.0],
            grid_axis_x_color: [0.9, 0.33, 0.3, 1.0],
            grid_axis_z_color: [0.42, 0.61, 0.96, 1.0],
        };
        let draw = GpuMeshDraw {
            mesh_id: sphere_id,
            selected: 0,
            opacity: 1.0,
            slots_ptr: std::ptr::null(),
            slot_count: 0,
            _pad: 0,
        };
        // Render unmasked baseline first to capture exact maximum unmasked clay brightness.
        let mut base_px = vec![0u8; (w * h * 4) as usize];
        gpu.render_frame(&mut scene, &desc, &[draw], &GpuOverlayDesc::default(), &mut base_px)
            .expect("baseline render failed");

        // Mask the right hemisphere (x >= 0.0) to 1.0 and leave left hemisphere unmasked (0.0).
        {
            let m = scene.get_mut(sphere_id).unwrap();
            let px_x = m.geom.px.clone();
            let mask = m.attrs.ensure_sculpt_mask(vc);
            for v in 0..vc {
                mask[v] = if px_x[v] >= 0.0 { 1.0 } else { 0.0 };
            }
            m.dirty.mark_attribute_dirty(dittomesh_core::dirty::DirtyFlags::MASK, None);
        }
        let mut masked_px = vec![0u8; (w * h * 4) as usize];
        gpu.render_frame(&mut scene, &desc, &[draw], &GpuOverlayDesc::default(), &mut masked_px)
            .expect("masked render failed");

        // NO pixel anywhere on the masked render may become brighter than its unmasked baseline!
        let mut max_overshoot = 0i32;
        let mut masked_darker_count = 0usize;
        for i in (0..base_px.len()).step_by(4) {
            let b_luma = (base_px[i] as i32 + base_px[i + 1] as i32 + base_px[i + 2] as i32) / 3;
            let m_luma = (masked_px[i] as i32 + masked_px[i + 1] as i32 + masked_px[i + 2] as i32) / 3;
            max_overshoot = max_overshoot.max(m_luma - b_luma);
            if b_luma > 60 && m_luma + 30 < b_luma {
                masked_darker_count += 1;
            }
        }
        assert!(
            max_overshoot <= 4,
            "Sculpt mask boundary must NEVER create a bright white halo (max_overshoot={max_overshoot})"
        );
        assert!(
            masked_darker_count > 1000,
            "Masked hemisphere must visibly darken in Vulkan/Metal render (darkened={masked_darker_count})"
        );
    }

    #[test]
    fn vulkan_or_metal_renders_grid_and_edit_overlays() {
        let mut gpu = GpuViewport::new().expect("Expected Vulkan or Metal GPU adapter");
        let mut scene = Scene::new();
        let cube_id = scene.add_mesh(dittomesh_core::primitives::make_cube(1.8));
        let (w, h) = (160u32, 120u32);
        let eye = [2.5f32, 2.0, 3.0];
        let view_proj = look_at_persp(eye, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], w as f32 / h as f32);
        let desc = GpuFrameDesc {
            width: w,
            height: h,
            view_proj,
            camera_pos: eye,
            camera_ortho: 0,
            camera_view_dir: norm(eye),
            camera_distance: 4.3,
            camera_right: [1.0, 0.0, 0.0],
            grid_minor_step: 1.0,
            camera_up: [0.0, 1.0, 0.0],
            grid_fade_radius: 10.0,
            grid_half_size: [0.55, 0.4142],
            grid_center_xz: [0.0, 0.0],
            shading_mode: 0,
            channel_solo: 0,
            show_grid: 1,
            bloom: 1,
            top_color: [0.07, 0.07, 0.09, 1.0],
            bottom_color: [0.05, 0.05, 0.07, 1.0],
            outline_color: [0.74, 0.69, 0.95, 1.0],
            grid_line_color: [0.5, 0.5, 0.55, 1.0],
            grid_axis_x_color: [0.9, 0.33, 0.3, 1.0],
            grid_axis_z_color: [0.42, 0.61, 0.96, 1.0],
        };
        let draw = GpuMeshDraw {
            mesh_id: cube_id,
            selected: 0,
            opacity: 1.0,
            slots_ptr: std::ptr::null(),
            slot_count: 0,
            _pad: 0,
        };
        let tris: [f32; 21] = [
            -0.9, 0.9, 0.9, 1.0, 0.2, 0.8, 0.5,
             0.9, 0.9, 0.9, 1.0, 0.2, 0.8, 0.5,
             0.9,-0.9, 0.9, 1.0, 0.2, 0.8, 0.5,
        ];
        let lines: [f32; 14] = [
            -0.9, 0.9, 0.9, 1.0, 0.2, 0.8, 1.0,
             0.9, 0.9, 0.9, 1.0, 0.2, 0.8, 1.0,
        ];
        let overlays = GpuOverlayDesc {
            depth_line_verts: lines.as_ptr(),
            depth_line_vert_count: 2,
            depth_tri_verts: tris.as_ptr(),
            depth_tri_vert_count: 3,
            ..Default::default()
        };
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        let written = gpu
            .render_frame(&mut scene, &desc, &[draw], &overlays, &mut pixels)
            .expect("Vulkan/Metal grid + overlay render_frame failed");
        assert_eq!(written, pixels.len());
        assert_eq!(gpu.overlay_upload_count(), 2, "First frame must upload depth_lines and depth_tris once each");

        // Orbit the camera across 9 more frames with identical static overlays: zero redundant VBO uploads.
        for step in 1..10 {
            let angle = (step as f32) * 0.2;
            let orbit_eye = [2.5 * angle.cos() + 3.0 * angle.sin(), 2.0, 3.0 * angle.cos() - 2.5 * angle.sin()];
            let orbit_desc = GpuFrameDesc {
                view_proj: look_at_persp(orbit_eye, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], w as f32 / h as f32),
                camera_pos: orbit_eye,
                camera_view_dir: norm(orbit_eye),
                ..desc
            };
            gpu.render_frame(&mut scene, &orbit_desc, &[draw], &overlays, &mut pixels)
                .expect("Orbit render_frame failed");
        }
        assert_eq!(
            gpu.overlay_upload_count(),
            2,
            "Camera-only orbits with unchanged overlay vertices must skip redundant VBO uploads"
        );

        // Mutating an overlay vertex must trigger an upload on the changed VBO only.
        let mut updated_lines = lines;
        updated_lines[0] = -0.85;
        let updated_overlays = GpuOverlayDesc {
            depth_line_verts: updated_lines.as_ptr(),
            ..overlays
        };
        gpu.render_frame(&mut scene, &desc, &[draw], &updated_overlays, &mut pixels)
            .expect("Updated overlay render_frame failed");
        assert_eq!(
            gpu.overlay_upload_count(),
            3,
            "Changing only depth_lines must re-upload depth_lines while keeping depth_tris cached"
        );
        // Across all 11 frames (initial + 9 orbits + 1 overlay edit), the mesh bind group was
        // allocated ONLY ONCE on frame 1 (zero emissive bind groups without glowing textures, and zero descriptor churn).
        assert_eq!(
            gpu.mesh_bg_create_count(),
            1,
            "1 mesh bind group should be created once on frame 1 and reused across all 10 follow-up frames"
        );

        // Uploading a new texture + updating it in-place must allocate 1 bind group on first attach,
        // 0 on in-place pixel update, and 1 when resized to new dimensions.
        let tex_a = vec![0xFF4488CCu32; 16];
        assert!(gpu.upload_texture_bgra(7, 4, 4, &tex_a, 1));
        let slot = GpuMaterialSlot {
            base_tex_key: 7,
            ..Default::default()
        };
        let tex_draw = GpuMeshDraw {
            slots_ptr: &slot,
            slot_count: 1,
            ..draw
        };
        gpu.render_frame(&mut scene, &desc, &[tex_draw], &updated_overlays, &mut pixels)
            .expect("Textured frame 1 failed");
        assert_eq!(gpu.mesh_bg_create_count(), 2, "Attaching new base texture updates mesh bind group once");

        let tex_a_updated = vec![0xFFCC8844u32; 16];
        assert!(gpu.upload_texture_bgra(7, 4, 4, &tex_a_updated, 2));
        gpu.render_frame(&mut scene, &desc, &[tex_draw], &updated_overlays, &mut pixels)
            .expect("Textured frame 2 failed");
        assert_eq!(gpu.mesh_bg_create_count(), 2, "In-place pixel update reuses the same TextureView and BindGroup");

        let tex_resized = vec![0xFF22AA66u32; 64];
        assert!(gpu.upload_texture_bgra(7, 8, 8, &tex_resized, 3));
        gpu.render_frame(&mut scene, &desc, &[tex_draw], &updated_overlays, &mut pixels)
            .expect("Resized texture frame failed");
        assert_eq!(gpu.mesh_bg_create_count(), 3, "Texture resize allocates new TextureView and refreshes BindGroup");
    }

    #[test]
    fn all_black_emissive_texture_skips_bloom_until_glow_is_painted() {
        let Ok(mut gpu) = GpuViewport::new() else {
            return;
        };
        let mut scene = Scene::new();
        let id = scene.add_mesh(dittomesh_core::primitives::make_cube(1.0));
        assert!(gpu.upload_texture_bgra(501, 4, 4, &[0xFF10_1010; 16], 1));
        let mut em_pixels = vec![0xFF00_0000u32; 16];
        assert!(gpu.upload_texture_bgra(502, 4, 4, &em_pixels, 1));
        let slot = GpuMaterialSlot { base_tex_key: 501, emissive_tex_key: 502, udim_cols: 1, udim_rows: 1, ..Default::default() };
        let draw = [GpuMeshDraw { mesh_id: id, selected: 0, opacity: 1.0, slots_ptr: &slot, slot_count: 1, _pad: 0 }];
        let side = 160u32;
        let desc = GpuFrameDesc { bloom: 1, ..test_frame_desc(side, side, [0.0, 0.0, 4.0]) };
        let mut out = vec![0u8; (side * side * 4) as usize];
        gpu.render_frame(&mut scene, &desc, &draw, &GpuOverlayDesc::default(), &mut out).unwrap();
        assert!(
            gpu.targets.as_ref().is_some_and(|t| t.bloom.is_none()),
            "All-black emissive texture must skip allocating and running the bloom pipeline"
        );

        // Painting a glowing sub-rect (covering `(0, 3)` where `make_cube`'s `(0, 0)` UVs sample)
        // must immediately activate bloom and spread light outside the cube.
        em_pixels.fill(0xFFC0_6020);
        assert!(gpu.upload_texture_rect_bgra(502, 4, 4, 0, 2, 2, 2, &em_pixels, 2));
        let mut out_glow = vec![0u8; (side * side * 4) as usize];
        gpu.render_frame(&mut scene, &desc, &draw, &GpuOverlayDesc::default(), &mut out_glow).unwrap();
        assert!(
            gpu.targets.as_ref().is_some_and(|t| t.bloom.is_some()),
            "Non-black emissive sub-rect upload must immediately enable bloom"
        );
        let probe = ((side / 2 * side + 120) * 4 + 2) as usize;
        assert!(
            out_glow[probe] > out[probe],
            "Bloom should spread red light into the backdrop once emissive is painted: before={} after={}",
            out[probe],
            out_glow[probe]
        );
    }

    #[test]
    fn bloom_spreads_light_over_the_glowing_surface_and_far_around_it() {
        let Ok(mut gpu) = GpuViewport::new() else {
            return;
        };
        let mut scene = Scene::new();
        let id = scene.add_mesh(dittomesh_core::primitives::make_cube(1.0));
        assert!(gpu.upload_texture_bgra(401, 4, 4, &[0xFF10_1010; 16], 1));
        assert!(gpu.upload_texture_bgra(402, 4, 4, &[0xFFC0_6020; 16], 1));
        let slot = GpuMaterialSlot { base_tex_key: 401, emissive_tex_key: 402, udim_cols: 1, udim_rows: 1, ..Default::default() };
        let draw = [GpuMeshDraw { mesh_id: id, selected: 0, opacity: 1.0, slots_ptr: &slot, slot_count: 1, _pad: 0 }];
        let side = 160u32;
        let mut render = |bloom: u32| {
            let desc = GpuFrameDesc { bloom, ..test_frame_desc(side, side, [0.0, 0.0, 4.0]) };
            let mut out = vec![0u8; (side * side * 4) as usize];
            gpu.render_frame(&mut scene, &desc, &draw, &GpuOverlayDesc::default(), &mut out).unwrap();
            out
        };
        let (plain, bloomed) = (render(0), render(1));
        let gain = |x: u32| {
            let at = ((side / 2 * side + x) * 4 + 2) as usize;
            bloomed[at] as i32 - plain[at] as i32
        };
        // The face adds a part of its own light to itself, as in a camera, but it keeps its colour.
        let face = gain(side / 2);
        assert!(face > 10, "the glowing face changed by {face}");
        let at = ((side / 2 * side + side / 2) * 4) as usize;
        assert!(bloomed[at + 2] > bloomed[at] + 40, "the face lost its colour: {:?}", &bloomed[at..at + 3]);
        // The cube ends 32 pixels from the middle. Its light fades from there and still reaches the edge of the picture.
        let row = [120, 130, 145, 159].map(gain);
        assert!(row.windows(2).all(|two| two[0] > two[1]), "not fading: {row:?}");
        assert!(row[0] > 25 && row[3] > 2, "too little light around it: {row:?}");
    }

    #[test]
    fn vulkan_or_metal_openpbr_secondary_lobes_coat_fuzz_sss_and_opacity() {
        let mut gpu = GpuViewport::new().expect("Expected Vulkan or Metal GPU adapter");
        let mut scene = Scene::new();
        let sph = scene.add_mesh(dittomesh_core::primitives::make_quad_sphere(1.0, 4));
        let w = 160u32;
        let h = 160u32;
        let eye = [0.0f32, 0.0, 3.0];
        let desc = GpuFrameDesc {
            width: w,
            height: h,
            view_proj: look_at_persp(eye, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], 1.0),
            camera_pos: eye,
            camera_ortho: 0,
            camera_view_dir: [0.0, 0.0, 1.0],
            camera_distance: 3.0,
            camera_right: [1.0, 0.0, 0.0],
            grid_minor_step: 0.25,
            camera_up: [0.0, 1.0, 0.0],
            grid_fade_radius: 10.0,
            grid_half_size: [10.0, 10.0],
            grid_center_xz: [0.0, 0.0],
            shading_mode: 0,
            channel_solo: 0,
            show_grid: 0,
            bloom: 0,
            top_color: [0.02, 0.02, 0.03, 1.0],
            bottom_color: [0.02, 0.02, 0.03, 1.0],
            outline_color: [0.0; 4],
            grid_line_color: [0.0; 4],
            grid_axis_x_color: [0.0; 4],
            grid_axis_z_color: [0.0; 4],
        };
        let ov = GpuOverlayDesc::default();

        // Matte terracotta base (rough=0.95, metal=0.0)
        let base_px = vec![0xFFB04433u32; 16];
        let aorm_px = vec![0xFFFFF200u32; 16]; // AO=1, Rough=242/255 (~0.95), Metal=0
        assert!(gpu.upload_texture_bgra(10, 4, 4, &base_px, 1));
        assert!(gpu.upload_texture_bgra(11, 4, 4, &aorm_px, 1));

        let render_with_lobes = |gpu: &mut GpuViewport, scene: &mut Scene, base_key: u64, openpbr_key: u64| {
            let slot = GpuMaterialSlot {
                base_tex_key: base_key,
                aorm_tex_key: 11,
                openpbr_tex_key: openpbr_key,
                udim_cols: 1,
                udim_rows: 1,
                ..Default::default()
            };
            let draw = GpuMeshDraw {
                mesh_id: sph,
                selected: 0,
                opacity: 1.0,
                slots_ptr: &slot,
                slot_count: 1,
                _pad: 0,
            };
            let mut buf = vec![0u8; (w * h * 4) as usize];
            gpu.render_frame(scene, &desc, &[draw], &ov, &mut buf).expect("render failed");
            buf
        };
        let luma_at = |buf: &[u8], x: u32, y: u32| -> f32 {
            let o = ((y * w + x) * 4) as usize;
            0.2126 * buf[o + 2] as f32 + 0.7152 * buf[o + 1] as f32 + 0.0722 * buf[o] as f32
        };

        let bare = render_with_lobes(&mut gpu, &mut scene, 10, 0);

        // 1. Coat (R=255, G=16 (~0.06 rough), B=0, A=0): sharp coat highlight peak must exceed bare matte sphere!
        let coat_px = vec![0x00FF1000u32; 16];
        assert!(gpu.upload_texture_bgra(12, 4, 4, &coat_px, 1));
        let coated = render_with_lobes(&mut gpu, &mut scene, 10, 12);
        let mut bare_peak = 0.0f32;
        let mut coat_peak = 0.0f32;
        for y in 20..(h - 20) {
            for x in 20..(w - 20) {
                bare_peak = bare_peak.max(luma_at(&bare, x, y));
                coat_peak = coat_peak.max(luma_at(&coated, x, y));
            }
        }
        assert!(
            coat_peak > bare_peak + 20.0,
            "OpenPBR coat must produce crisp specular highlight above matte base (coat_peak={coat_peak}, bare_peak={bare_peak})"
        );

        // 2. Fuzz / Sheen (R=0, G=0, B=255, A=0): grazing rim must brighten visibly over bare matte sphere.
        let fuzz_px = vec![0x000000FFu32; 16];
        assert!(gpu.upload_texture_bgra(13, 4, 4, &fuzz_px, 1));
        let fuzzed = render_with_lobes(&mut gpu, &mut scene, 10, 13);
        let mut bare_rim = 0.0f32;
        let mut fuzz_rim = 0.0f32;
        let cx = w as f32 * 0.5;
        let cy = h as f32 * 0.5;
        let mut rim_n = 0u32;
        for y in 0..h {
            for x in 0..w {
                let r = ((x as f32 - cx).hypot(y as f32 - cy)) / (w as f32 * 0.5);
                if (0.58..=0.66).contains(&r) {
                    bare_rim += luma_at(&bare, x, y);
                    fuzz_rim += luma_at(&fuzzed, x, y);
                    rim_n += 1;
                }
            }
        }
        assert!(rim_n > 50);
        assert!(
            fuzz_rim / rim_n as f32 > bare_rim / rim_n as f32 + 4.0,
            "OpenPBR fuzz/sheen must brighten grazing rim (fuzz={}, bare={})",
            fuzz_rim / rim_n as f32,
            bare_rim / rim_n as f32,
        );

        // 3. Subsurface (R=0, G=0, B=0, A=255): light reaches a little past the terminator (bottom-right), as in OpenPBR, without lighting up the shadow.
        let sss_px = vec![0xFF000000u32; 16];
        assert!(gpu.upload_texture_bgra(14, 4, 4, &sss_px, 1));
        let sss_img = render_with_lobes(&mut gpu, &mut scene, 10, 14);
        let mut bare_shadow = 0.0f32;
        let mut sss_shadow = 0.0f32;
        let mut sh_n = 0u32;
        for y in (h / 2 + 10)..(h / 2 + 45) {
            for x in (w / 2 + 10)..(w / 2 + 45) {
                let r = ((x as f32 - cx).hypot(y as f32 - cy)) / (w as f32 * 0.5);
                if r < 0.62 {
                    bare_shadow += luma_at(&bare, x, y);
                    sss_shadow += luma_at(&sss_img, x, y);
                    sh_n += 1;
                }
            }
        }
        assert!(sh_n > 50);
        let gain = (sss_shadow - bare_shadow) / sh_n as f32;
        assert!((0.3..4.0).contains(&gain), "OpenPBR subsurface must soften the terminator and no more (gain={gain})");

        // 4. Opacity cutout (alpha = 0 in base_color): center pixel must discard to dark backdrop!
        let cutout_px = vec![0x00B04433u32; 16];
        assert!(gpu.upload_texture_bgra(15, 4, 4, &cutout_px, 1));
        let cutout = render_with_lobes(&mut gpu, &mut scene, 15, 0);
        let center_bare = luma_at(&bare, w / 2, h / 2);
        let center_cutout = luma_at(&cutout, w / 2, h / 2);
        assert!(center_bare > 40.0);
        assert!(
            center_cutout < 12.0,
            "OpenPBR geometry_opacity=0 must discard to backdrop (center_cutout={center_cutout}, center_bare={center_bare})"
        );
    }

    fn test_frame_desc(w: u32, h: u32, eye: [f32; 3]) -> GpuFrameDesc {
        let target = [0.0f32, 0.0, 0.0];
        let up = [0.0f32, 1.0, 0.0];
        let view_proj = look_at_persp(eye, target, up, w as f32 / h as f32);
        let dir = norm([eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]]);
        let right = norm(cross(up, dir));
        let cam_up = cross(dir, right);
        GpuFrameDesc {
            width: w,
            height: h,
            view_proj,
            camera_pos: eye,
            camera_ortho: 0,
            camera_view_dir: dir,
            camera_distance: dot(eye, eye).sqrt(),
            camera_right: right,
            grid_minor_step: 1.0,
            camera_up: cam_up,
            grid_fade_radius: 10.0,
            grid_half_size: [10.0, 10.0],
            grid_center_xz: [0.0, 0.0],
            shading_mode: 0,
            channel_solo: 0,
            show_grid: 0,
            bloom: 0,
            top_color: [0.05, 0.05, 0.07, 1.0],
            bottom_color: [0.05, 0.05, 0.07, 1.0],
            outline_color: [0.55, 0.45, 0.95, 1.0],
            grid_line_color: [0.3, 0.3, 0.35, 1.0],
            grid_axis_x_color: [0.9, 0.25, 0.25, 1.0],
            grid_axis_z_color: [0.25, 0.45, 0.9, 1.0],
        }
    }

    #[test]
    fn height_bump_shades_like_real_displacement_not_inverted() {
        let Ok(mut gpu) = GpuViewport::new() else {
            return;
        };
        let tex = 512u32;
        let count = (tex * tex) as usize;
        let mut scene = Scene::new();
        let mut flat = dittomesh_core::primitives::make_uv_sphere(1.0, 160, 120);
        flat.ensure_ray_bvh();
        let mut stack = dittomesh_core::MaterialLayerStack::new(tex, tex);
        stack.add_fill_layer("Base", [0.7, 0.7, 0.72, 1.0], 0.0, 0.5, 0.5);
        let pl = stack.add_paint_layer("Paint");
        let brush = dittomesh_core::MultiChannelBrush {
            channels: dittomesh_core::PbrChannelMask::HEIGHT,
            height: 1.0,
            radius: 0.45,
            strength: 1.0,
            falloff: dittomesh_core::FalloffCurve::Smooth,
            ..Default::default()
        };
        assert!(stack.paint_3d_material_ribbon(&flat, pl, &[[0.0, 0.0, 1.0]], brush, None, 1.0, [0.0; 3], 1, 1, false) > 0);
        stack.evaluate_full();
        let mut displaced = flat.clone();
        assert!(stack.displace_mesh_from_height(&mut displaced, 0.25, 0.5) > 0);
        let flat_id = scene.add_mesh(flat);
        let disp_id = scene.add_mesh(displaced);

        let mut base = vec![0u32; count];
        let mut aorm = vec![0u32; count];
        let mut nrm = vec![0u32; count];
        let mut em = vec![0u32; count];
        stack.pack_dirty_pbr_argb_flipped(&mut base, &mut aorm, Some(&mut nrm), Some(&mut em), true);
        let flat_aorm: Vec<u32> = aorm.iter().map(|p| (p & 0x00FF_FFFF) | 0x8000_0000).collect();
        assert!(gpu.upload_texture_bgra(201, tex, tex, &base, 1));
        assert!(gpu.upload_texture_bgra(202, tex, tex, &flat_aorm, 1));
        assert!(gpu.upload_texture_bgra(203, tex, tex, &nrm, 1));
        let slot = |normal: u64| GpuMaterialSlot {
            base_tex_key: 201,
            aorm_tex_key: 202,
            emissive_tex_key: 0,
            normal_tex_key: normal,
            openpbr_tex_key: 0,
            udim_cols: 1,
            udim_rows: 1,
        };
        let (w, h) = (192u32, 192u32);
        let desc = test_frame_desc(w, h, [0.0, 0.0, 3.2]);
        let ov = GpuOverlayDesc::default();
        let mut render = |mesh_id: u64, normal: u64| {
            let s = slot(normal);
            let draws = [GpuMeshDraw { mesh_id, selected: 0, opacity: 1.0, slots_ptr: &s, slot_count: 1, _pad: 0 }];
            let mut out = vec![0u8; (w * h * 4) as usize];
            gpu.render_frame(&mut scene, &desc, &draws, &ov, &mut out).unwrap();
            out
        };
        let plain = render(flat_id, 0);
        let bumped = render(flat_id, 203);
        let real = render(disp_id, 0);
        let luma = |img: &[u8], i: usize| img[i * 4] as f32 + img[i * 4 + 1] as f32 + img[i * 4 + 2] as f32;
        let (cx, cy, r) = (w as i32 / 2, h as i32 / 2, (w as i32) / 5);
        let mut dot = 0.0f64;
        let mut energy = 0.0f64;
        for y in (cy - r)..(cy + r) {
            for x in (cx - r)..(cx + r) {
                let i = (y as u32 * w + x as u32) as usize;
                let d_bump = (luma(&bumped, i) - luma(&plain, i)) as f64;
                let d_real = (luma(&real, i) - luma(&plain, i)) as f64;
                dot += d_bump * d_real;
                energy += d_real * d_real;
            }
        }
        assert!(energy > 1.0, "displaced geometry must change shading around the bump (energy={energy})");
        assert!(dot > 0.0, "height normal map must shade like the real raised surface, not inverted (correlation={dot})");
    }

    /// The viewport has to turn a baked map back into the high-poly normal, whatever the UVs do.
    #[test]
    fn baked_normal_map_shows_the_high_poly_normal_on_any_uv_layout() {
        use dittomesh_core::attr::{AttrColumn, AttrDomain, semantic};
        let Ok(mut gpu) = GpuViewport::new() else {
            return;
        };
        let tex = 128u32;
        let count = (tex * tex) as usize;
        let (w, h) = (96u32, 96u32);
        let tilt = [0.4f32, 0.25, 0.8818];
        type UvMap = fn(f32, f32) -> [f32; 2];
        let layouts: [(&str, UvMap); 6] = [
            ("upright", |u, v| [u, v]),
            ("mirrored in U", |u, v| [1.0 - u, v]),
            ("mirrored in V", |u, v| [u, 1.0 - v]),
            ("mirrored in both", |u, v| [1.0 - u, 1.0 - v]),
            ("stretched", |u, v| [u * 0.25, v]),
            ("sheared", |u, v| [u * 0.5 + v * 0.5, v]),
        ];
        for (case, (label, uv_of)) in layouts.into_iter().enumerate() {
            let pos = [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0f32];
            let uvs = vec![uv_of(0.0, 0.0), uv_of(1.0, 0.0), uv_of(1.0, 1.0), uv_of(0.0, 1.0)];
            let mut low = dittomesh_core::Mesh::from_triangles("Low", &pos, &[0, 1, 2, 0, 2, 3]);
            low.attrs.columns.insert((AttrDomain::Vertex, semantic::UV0.to_string()), AttrColumn::Vec2(uvs));
            let mut high = low.clone();
            for v in 0..4 {
                (high.geom.nx[v], high.geom.ny[v], high.geom.nz[v]) = (tilt[0], tilt[1], tilt[2]);
            }
            high.geom.recompute_aabb();
            high.ensure_ray_bvh();
            let map = dittomesh_core::material_layers::bake_tangent_normal_from_highpoly(
                &low, &high, tex, tex, 0.1, 8,
            );
            let mut stack = dittomesh_core::MaterialLayerStack::new(tex, tex);
            stack.add_fill_layer("Base", [0.7, 0.7, 0.7, 1.0], 0.0, 0.5, 0.5);
            stack.set_mesh_maps([(dittomesh_core::MeshMapKind::TangentNormal, map)].into_iter().collect());
            stack.evaluate_full();
            let (mut base, mut aorm, mut nrm) = (vec![0u32; count], vec![0u32; count], vec![0u32; count]);
            stack.pack_dirty_pbr_argb_flipped(&mut base, &mut aorm, Some(&mut nrm), None, true);
            let key = 700 + case as u64 * 3;
            assert!(gpu.upload_texture_bgra(key, tex, tex, &base, 1));
            assert!(gpu.upload_texture_bgra(key + 1, tex, tex, &aorm, 1));
            assert!(gpu.upload_texture_bgra(key + 2, tex, tex, &nrm, 1));
            let mut scene = Scene::new();
            let id = scene.add_mesh(low);
            let slot = GpuMaterialSlot {
                base_tex_key: key,
                aorm_tex_key: key + 1,
                emissive_tex_key: 0,
                normal_tex_key: key + 2,
                openpbr_tex_key: 0,
                udim_cols: 1,
                udim_rows: 1,
            };
            let draw = [GpuMeshDraw { mesh_id: id, selected: 0, opacity: 1.0, slots_ptr: &slot, slot_count: 1, _pad: 0 }];
            let mut desc = test_frame_desc(w, h, [0.0, 0.0, 2.8]);
            desc.show_grid = 0;
            desc.shading_mode = 0;
            desc.channel_solo = 2; // the final normal, as a colour
            let mut out = vec![0u8; (w * h * 4) as usize];
            gpu.render_frame(&mut scene, &desc, &draw, &GpuOverlayDesc::default(), &mut out).unwrap();
            for (x, y) in [(w / 2 + 9, h / 2 - 5), (w / 2 - 12, h / 2 + 7)] {
                let i = ((y * w + x) * 4) as usize;
                // Bytes are BGRA.
                let n = [out[i + 2], out[i + 1], out[i]].map(|c| c as f32 / 127.5 - 1.0);
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                let cos = (n[0] * tilt[0] + n[1] * tilt[1] + n[2] * tilt[2]) / len;
                let off = cos.clamp(-1.0, 1.0).acos().to_degrees();
                assert!(off < 1.5, "{label}: {off} degrees off, shown {n:?}, expected {tilt:?}");
            }
        }
    }

    #[test]
    fn height_bump_shades_raised_on_positive_and_mirrored_uv_islands() {
        let Ok(mut gpu) = GpuViewport::new() else {
            return;
        };
        let make_grid_mesh = |flip_u: bool, flip_v: bool| -> dittomesh_core::Mesh {
            let n = 48usize;
            let mut pos = Vec::with_capacity((n + 1) * (n + 1) * 3);
            let mut uvs = Vec::with_capacity((n + 1) * (n + 1));
            for iy in 0..=n {
                let fy = iy as f32 / n as f32;
                let y = fy * 2.0 - 1.0;
                let v = if flip_v { 1.0 - fy } else { fy };
                for ix in 0..=n {
                    let fx = ix as f32 / n as f32;
                    let x = fx * 2.0 - 1.0;
                    let u = if flip_u { 1.0 - fx } else { fx };
                    pos.extend_from_slice(&[x, y, 0.0]);
                    uvs.push([u, v]);
                }
            }
            let mut idx = Vec::with_capacity(n * n * 6);
            for iy in 0..n {
                for ix in 0..n {
                    let a = (iy * (n + 1) + ix) as u32;
                    let b = a + 1;
                    let c = ((iy + 1) * (n + 1) + ix + 1) as u32;
                    let d = ((iy + 1) * (n + 1) + ix) as u32;
                    idx.extend_from_slice(&[a, b, c, a, c, d]);
                }
            }
            let mut mesh = dittomesh_core::Mesh::from_triangles("Grid", &pos, &idx);
            let tri_uvs: Vec<[f32; 2]> = idx.iter().map(|&vi| uvs[vi as usize]).collect();
            mesh.attrs.columns.insert(
                (dittomesh_core::attr::AttrDomain::Corner, dittomesh_core::attr::semantic::UV0.to_string()),
                dittomesh_core::attr::AttrColumn::Vec2(tri_uvs),
            );
            mesh.attrs.columns.insert(
                (dittomesh_core::attr::AttrDomain::Vertex, dittomesh_core::attr::semantic::UV0.to_string()),
                dittomesh_core::attr::AttrColumn::Vec2(uvs),
            );
            mesh.ensure_ray_bvh();
            mesh
        };

        let tex = 256u32;
        let count = (tex * tex) as usize;
        let (w, h) = (160u32, 160u32);
        let desc = test_frame_desc(w, h, [0.0, 0.0, 2.8]);
        let ov = GpuOverlayDesc::default();

        for (case_idx, (label, flip_u, flip_v)) in [
            ("positive-det (+U/+V)", false, false),
            ("mirrored-U (-U/+V)", true, false),
            ("mirrored-V (+U/-V)", false, true),
        ]
        .into_iter()
        .enumerate()
        {
            let mut scene = Scene::new();
            let flat = make_grid_mesh(flip_u, flip_v);
            let mut stack = dittomesh_core::MaterialLayerStack::new(tex, tex);
            stack.add_fill_layer("Base", [0.7, 0.7, 0.72, 1.0], 0.0, 0.5, 0.5);
            let pl = stack.add_paint_layer("Paint");
            let brush = dittomesh_core::MultiChannelBrush {
                channels: dittomesh_core::PbrChannelMask::HEIGHT,
                height: 1.0,
                radius: 0.45,
                strength: 1.0,
                falloff: dittomesh_core::FalloffCurve::Smooth,
                ..Default::default()
            };
            assert!(
                stack.paint_3d_material_ribbon(&flat, pl, &[[0.0, 0.0, 0.0]], brush, None, 1.0, [0.0; 3], 1, 1, false) > 0,
                "{label}: height dab must paint texels"
            );
            stack.evaluate_full();

            let mut displaced = flat.clone();
            assert!(stack.displace_mesh_from_height(&mut displaced, 0.22, 0.5) > 0);
            let flat_id = scene.add_mesh(flat);
            let disp_id = scene.add_mesh(displaced);

            let mut base = vec![0u32; count];
            let mut aorm = vec![0u32; count];
            let mut nrm = vec![0u32; count];
            let mut em = vec![0u32; count];
            let mut rects = [[0u32; 4]; 16];
            let (rcnt, _) = stack.pack_dirty_pbr_tiles_argb_flipped(&mut base, &mut aorm, Some(&mut nrm), Some(&mut em), &mut rects, true);
            assert!(rcnt > 0);
            let flat_aorm: Vec<u32> = aorm.iter().map(|p| (p & 0x00FF_FFFF) | 0x8000_0000).collect();
            let kbase = 300 + (case_idx as u64) * 10;
            assert!(gpu.upload_texture_bgra(kbase, tex, tex, &base, 1));
            assert!(gpu.upload_texture_bgra(kbase + 1, tex, tex, &flat_aorm, 1));
            assert!(gpu.upload_texture_bgra(kbase + 2, tex, tex, &nrm, 1));

            let mut render = |mesh_id: u64, normal_key: u64| {
                let s = GpuMaterialSlot {
                    base_tex_key: kbase,
                    aorm_tex_key: kbase + 1,
                    emissive_tex_key: 0,
                    normal_tex_key: normal_key,
                    openpbr_tex_key: 0,
                    udim_cols: 1,
                    udim_rows: 1,
                };
                let draws = [GpuMeshDraw { mesh_id, selected: 0, opacity: 1.0, slots_ptr: &s, slot_count: 1, _pad: 0 }];
                let mut out = vec![0u8; (w * h * 4) as usize];
                gpu.render_frame(&mut scene, &desc, &draws, &ov, &mut out).unwrap();
                out
            };

            let plain = render(flat_id, 0);
            let bumped = render(flat_id, kbase + 2);
            let real = render(disp_id, 0);
            let luma = |img: &[u8], i: usize| img[i * 4] as f32 + img[i * 4 + 1] as f32 + img[i * 4 + 2] as f32;
            let (cx, cy, r) = (w as i32 / 2, h as i32 / 2, (w as i32) / 4);
            let mut dot = 0.0f64;
            let mut energy = 0.0f64;
            for y in (cy - r)..(cy + r) {
                for x in (cx - r)..(cx + r) {
                    let i = (y as u32 * w + x as u32) as usize;
                    let d_bump = (luma(&bumped, i) - luma(&plain, i)) as f64;
                    let d_real = (luma(&real, i) - luma(&plain, i)) as f64;
                    dot += d_bump * d_real;
                    energy += d_real * d_real;
                }
            }
            assert!(energy > 1.0, "{label}: displaced geometry must change shading (energy={energy})");
            assert!(
                dot > 0.0,
                "{label}: positive height must shade raised outward, never inverted (correlation={dot})"
            );
        }
    }

    #[test]
    fn dyntopo_steps_send_only_what_changed_and_draw_the_same_picture_as_a_whole_upload() {
        dyntopo_steps_send_only_what_changed(false);
    }

    /// A mesh with UV seams draws some vertices more than once, so its render copy is not the mesh's
    /// own vertex list: every painted or imported mesh is of this kind.
    #[test]
    fn dyntopo_steps_on_a_mesh_with_uv_seams_send_only_what_changed_and_draw_the_same_picture() {
        dyntopo_steps_send_only_what_changed(true);
    }

    /// A stroke that keeps refining one place makes the kernel sort the vertices under the brush by
    /// position, which renumbers them without changing the surface. The viewport follows that from
    /// the marks the sort leaves: after each sort it draws what a viewport that sends the whole
    /// mesh draws, with and without UV seams.
    #[test]
    fn a_stroke_that_sorts_the_vertices_under_the_brush_draws_the_same_picture_as_a_whole_upload() {
        use dittomesh_core::{BrushKind, BrushParams, FalloffCurve, MeshMode};
        for uv_seams in [false, true] {
            let mut gpu = GpuViewport::new().expect("Expected Vulkan or Metal GPU adapter");
            let mut scene = Scene::new();
            let mut sphere = dittomesh_core::primitives::make_icosphere(1.0, 6);
            sphere.geom.recompute_normals_full();
            if uv_seams {
                sphere.uv_project_box(1.0);
            }
            sphere.set_mode(MeshMode::Sculpt);
            sphere.ensure_pbvh(true);
            let mesh_id = scene.add_mesh(sphere);

            let desc = test_frame_desc(160, 160, [0.0, 0.0, 3.2]);
            let draws = [GpuMeshDraw { mesh_id, selected: 0, opacity: 1.0, slots_ptr: std::ptr::null(), slot_count: 0, _pad: 0 }];
            let ov = GpuOverlayDesc::default();
            let mut shown = vec![0u8; 160 * 160 * 4];
            gpu.render_frame(&mut scene, &desc, &draws, &ov, &mut shown).unwrap();

            let brush = BrushParams { kind: BrushKind::Draw, falloff: FalloffCurve::Smooth, radius: 0.2, strength: 0.3, ..Default::default() };
            let (mut sorts, mut compared) = (0, 0);
            const STEPS: usize = 40;
            for step in 0..STEPS {
                let angle = step as f32 * 0.004;
                let normal = [angle.sin(), 0.0, angle.cos()];
                let sorted = {
                    let m = scene.get_mut(mesh_id).unwrap();
                    let center = m.raycast([normal[0] * 4.0, 0.013, normal[2] * 4.0], [-normal[0], 0.0, -normal[2]], 10.0).map_or(normal, |h| h.position);
                    m.dyntopo_refine_in_sphere(center, 0.2, 0.012);
                    if step == 0 {
                        m.begin_sculpt_stroke(BrushKind::Draw, center);
                    }
                    m.sculpt_dab(center, normal, brush);
                    std::mem::replace(&mut sorts, m.pbvh.position_sorts) != m.pbvh.position_sorts
                };
                gpu.render_frame(&mut scene, &desc, &draws, &ov, &mut shown).unwrap();
                if sorted || step == STEPS - 1 {
                    let mut fresh = GpuViewport::new().expect("Expected Vulkan or Metal GPU adapter");
                    let mut expected = vec![0u8; shown.len()];
                    fresh.render_frame(&mut scene, &desc, &draws, &ov, &mut expected).unwrap();
                    let differing = shown.chunks_exact(4).zip(expected.chunks_exact(4)).filter(|(a, b)| a != b).count();
                    assert_eq!(differing, 0, "UV seams {uv_seams}, step {step}: {differing} pixels differ from a whole upload of the mesh");
                    assert!(expected.chunks_exact(4).any(|px| px != &expected[..4]), "step {step}: the picture must show the mesh");
                    compared += 1;
                }
            }
            assert!(sorts >= 2 && compared >= 3, "UV seams {uv_seams}: the stroke must sort more than once, got {sorts}");
        }
    }

    fn dyntopo_steps_send_only_what_changed(uv_seams: bool) {
        use dittomesh_core::{BrushKind, BrushParams, FalloffCurve, MeshMode};
        let mut gpu = GpuViewport::new().expect("Expected Vulkan or Metal GPU adapter");
        let mut scene = Scene::new();
        let mut sphere = dittomesh_core::primitives::make_icosphere(1.0, 5);
        sphere.geom.recompute_normals_full();
        if uv_seams {
            sphere.uv_project_box(1.0);
        }
        sphere.set_mode(MeshMode::Sculpt);
        sphere.ensure_pbvh(true);
        let mesh_id = scene.add_mesh(sphere);

        let desc = test_frame_desc(160, 160, [0.0, 0.0, 3.2]);
        let draws = [GpuMeshDraw {
            mesh_id,
            selected: 0,
            opacity: 1.0,
            slots_ptr: std::ptr::null(),
            slot_count: 0,
            _pad: 0,
        }];
        let ov = GpuOverlayDesc::default();
        let mut shown = vec![0u8; 160 * 160 * 4];
        gpu.render_frame(&mut scene, &desc, &draws, &ov, &mut shown).unwrap();
        let whole_mesh_bytes = gpu.stats().vbo_bytes_uploaded;
        gpu.reset_stats();

        let brush = BrushParams { kind: BrushKind::Draw, falloff: FalloffCurve::Smooth, radius: 0.22, strength: 0.4, ..Default::default() };
        let (mut grew, mut shrank) = (0, 0);
        const STEPS: usize = 36;
        for step in 0..STEPS {
            let angle = step as f32 * 0.21;
            let center = [angle.sin() * 0.6, 0.25 * (angle * 0.7).cos(), (1.0 - 0.36 * angle.sin().powi(2) - 0.0625 * (angle * 0.7).cos().powi(2)).sqrt()];
            {
                let m = scene.get_mut(mesh_id).unwrap();
                let (tris_before, verts_before) = (m.geom.tri_count(), m.geom.vertex_count());
                // Fine detail splits edges, coarse detail on the way back collapses what was split.
                m.dyntopo_refine_in_sphere(center, 0.22, if step % 3 == 2 { 0.11 } else { 0.022 });
                grew += usize::from(m.geom.tri_count() > tris_before);
                shrank += usize::from(m.geom.vertex_count() < verts_before);
                m.begin_sculpt_stroke(BrushKind::Draw, center);
                m.sculpt_dab(center, center, brush);
                m.end_sculpt_stroke();
            }
            gpu.render_frame(&mut scene, &desc, &draws, &ov, &mut shown).unwrap();

            // A viewport that has never seen the mesh sends all of it: both must draw the same picture.
            if step % 12 == 11 {
                let mut fresh = GpuViewport::new().expect("Expected Vulkan or Metal GPU adapter");
                let mut expected = vec![0u8; shown.len()];
                fresh.render_frame(&mut scene, &desc, &draws, &ov, &mut expected).unwrap();
                let differing = shown.chunks_exact(4).zip(expected.chunks_exact(4)).filter(|(a, b)| a != b).count();
                assert_eq!(differing, 0, "step {step}: {differing} pixels differ from a whole upload of the mesh");
                assert!(expected.chunks_exact(4).any(|px| px != &expected[..4]), "step {step}: the picture must show the mesh");
            }
        }
        assert!(grew >= 8 && shrank >= 4, "the stroke must both split ({grew}) and collapse ({shrank})");
        let stats = gpu.stats();
        // The whole mesh is sent when its buffers must grow and when the kernel renumbers the mesh to
        // rebuild its spatial index, which a mesh this small does every few steps: the index has 30
        // leaves here and is rebuilt once 12 of them were patched, so one leaf more or less moves a
        // rebuild by several steps. The thorough refine gives 6 whole uploads (7 with UV seams, where
        // the first topology change also builds the copy that later ones are followed in). The
        // focused one keeps the patched leaves in order itself and never rebuilds the index for
        // them, so it stays below that.
        let whole = 10;
        assert!(stats.vbo_full_uploads <= whole && stats.ibo_uploads <= whole, "too many whole uploads: {} vertex, {} index", stats.vbo_full_uploads, stats.ibo_uploads);
        assert!(stats.vbo_partial_uploads as usize >= STEPS - whole as usize, "most steps must send only what changed, got {}", stats.vbo_partial_uploads);
        // The brush covers a large part of a mesh this small, and the mesh grows by half on the way:
        // sending all of it in every step would be about 45 times `whole_mesh_bytes`, the ten whole
        // uploads allowed above are 13 times, and the thorough refine sends 15 times in all.
        assert!(
            stats.vbo_bytes_uploaded < whole_mesh_bytes * STEPS as u64 * 2 / 3,
            "{} bytes of vertices in {STEPS} steps, where the whole mesh is {whole_mesh_bytes}",
            stats.vbo_bytes_uploaded
        );
    }

    #[test]
    fn partial_vbo_streaming_sculpt_and_edit_drag_upload_only_dirty_ranges() {
        use dittomesh_core::{BrushKind, BrushParams, FalloffCurve, MeshMode};
        let mut gpu = GpuViewport::new().expect("Expected Vulkan or Metal GPU adapter");
        let mut scene = Scene::new();
        // subdiv 5 => 10,242 verts (~491 KB VBO, 20 PBVH leaves of 512 verts).
        let mut sphere = dittomesh_core::primitives::make_icosphere(1.0, 5);
        sphere.set_mode(MeshMode::Sculpt);
        let mesh_id = scene.add_mesh(sphere);

        let desc = test_frame_desc(128, 128, [0.0, 0.0, 3.2]);
        let draws = [GpuMeshDraw {
            mesh_id,
            selected: 0,
            opacity: 1.0,
            slots_ptr: std::ptr::null(),
            slot_count: 0,
            _pad: 0,
        }];
        let mut out = vec![0u8; 128 * 128 * 4];
        let ov = GpuOverlayDesc::default();

        // Warmup initial full upload.
        gpu.render_frame(&mut scene, &desc, &draws, &ov, &mut out).unwrap();
        let initial_vbo_bytes = gpu.stats().vbo_bytes_uploaded;
        assert!(initial_vbo_bytes >= 10_000 * 48, "Expected >= 10,000 verts uploaded, got {initial_vbo_bytes}");
        assert_eq!(gpu.stats().ibo_uploads, 1);

        // 1. Sculpt dab touching a small radius => strictly partial VBO upload, 0 IBO uploads!
        gpu.reset_stats();
        let bp = BrushParams {
            kind: BrushKind::Draw,
            falloff: FalloffCurve::Smooth,
            radius: 0.12,
            strength: 0.35,
            ..Default::default()
        };
        {
            let m = scene.get_mut(mesh_id).unwrap();
            let p = [0.577_350_26_f32, 0.577_350_26, 0.577_350_26];
            m.begin_sculpt_stroke(BrushKind::Draw, p);
            let dab = m.sculpt_dab(p, p, bp);
            assert!(
                dab.modified_vertices > 0 && dab.modified_vertices < 500,
                "Expected localized dab, touched={}",
                dab.modified_vertices
            );
        }
        gpu.render_frame(&mut scene, &desc, &draws, &ov, &mut out).unwrap();
        let s_sculpt = gpu.stats();
        assert_eq!(s_sculpt.vbo_partial_uploads, 1, "Sculpt dab must use partial VBO upload");
        assert_eq!(s_sculpt.vbo_full_uploads, 0, "Sculpt dab must not trigger full VBO upload");
        assert_eq!(s_sculpt.ibo_uploads, 0, "Sculpt dab must not re-upload IBO");
        assert!(
            s_sculpt.vbo_bytes_uploaded > 0 && s_sculpt.vbo_bytes_uploaded < initial_vbo_bytes / 5,
            "Expected partial sculpt VBO bytes < 20% of full ({initial_vbo_bytes}), got {}",
            s_sculpt.vbo_bytes_uploaded
        );

        // 2. Edit-mode drag of 4 vertices => strictly partial VBO upload, 0 IBO uploads!
        {
            let m = scene.get_mut(mesh_id).unwrap();
            m.set_mode(MeshMode::Edit);
            m.attrs.vert_select.resize(m.geom.vertex_count(), false);
            for v in 0..4 {
                m.attrs.vert_select.set(v, true);
            }
        }
        // One mode-transition sync so Edit-mode split-normal cache is established.
        gpu.render_frame(&mut scene, &desc, &draws, &ov, &mut out).unwrap();
        let edit_full_bytes = gpu.stats().vbo_bytes_uploaded.max(initial_vbo_bytes);
        gpu.reset_stats();
        {
            let m = scene.get_mut(mesh_id).unwrap();
            let mut sess = std::mem::take(&mut m.transform_session);
            assert_eq!(sess.begin(m), 4);
            let mat: [f32; 16] = [
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.05, 0.08, 0.0, 1.0,
            ];
            assert_eq!(sess.update(m, &mat), 4);
            m.transform_session = sess;
        }
        gpu.render_frame(&mut scene, &desc, &draws, &ov, &mut out).unwrap();
        let s_edit = gpu.stats();
        assert_eq!(s_edit.vbo_partial_uploads, 1, "Edit drag must use partial VBO upload");
        assert_eq!(s_edit.vbo_full_uploads, 0, "Edit drag must not trigger full VBO upload");
        assert_eq!(s_edit.ibo_uploads, 0, "Edit drag must not re-upload IBO");
        assert!(
            s_edit.vbo_bytes_uploaded > 0 && s_edit.vbo_bytes_uploaded < edit_full_bytes / 5,
            "Expected partial edit VBO bytes < 20% of full ({edit_full_bytes}), got {}",
            s_edit.vbo_bytes_uploaded
        );
    }

    #[test]
    fn hidden_backs_are_not_drawn_and_give_no_outline() {
        let Ok(mut gpu) = GpuViewport::new() else {
            return;
        };
        let mut scene = Scene::new();
        // The camera is inside, so it sees only backs.
        let mesh_id = scene.add_mesh(dittomesh_core::primitives::make_cube(10.0));
        let (w, h) = (32u32, 32u32);
        let mut picture = |scene: &mut Scene, draws: &[GpuMeshDraw], shading: i32| {
            let mut out = vec![0u8; (w * h * 4) as usize];
            let desc = GpuFrameDesc { shading_mode: shading, ..test_frame_desc(w, h, [0.0, 0.0, 1.0]) };
            gpu.render_frame(scene, &desc, draws, &GpuOverlayDesc::default(), &mut out).unwrap();
            out
        };
        for selected in [0, 1] {
            let draws = [GpuMeshDraw { mesh_id, selected, opacity: 1.0, slots_ptr: std::ptr::null(), slot_count: 0, _pad: 0 }];
            let nothing = picture(&mut scene, &[], 0);
            assert!(picture(&mut scene, &draws, 0) != nothing);
            let xray = picture(&mut scene, &draws, 3);
            scene.get_mut(mesh_id).unwrap().hidden_backs.set(0, true);
            assert!(picture(&mut scene, &draws, 0) == nothing);
            assert!(picture(&mut scene, &draws, 3) != nothing);
            scene.get_mut(mesh_id).unwrap().hidden_backs.set(0, false);
            assert!(picture(&mut scene, &draws, 3) == xray);
        }
    }

    #[test]
    fn outline_mask_is_redrawn_only_when_the_camera_selection_or_shape_changes() {
        let Ok(mut gpu) = GpuViewport::new() else {
            return;
        };
        let mut scene = Scene::new();
        let mesh_id = scene.add_mesh(dittomesh_core::primitives::make_icosphere(1.0, 3));
        let other_id = scene.add_mesh(dittomesh_core::primitives::make_cube(0.5));
        let draw = |mesh_id, selected| GpuMeshDraw { mesh_id, selected, opacity: 1.0, slots_ptr: std::ptr::null(), slot_count: 0, _pad: 0 };
        let both = [draw(mesh_id, 1), draw(other_id, 0)];
        let ov = GpuOverlayDesc::default();
        let (w, h) = (128u32, 128u32);
        let desc = test_frame_desc(w, h, [0.0, 0.0, 3.2]);
        let mut first = vec![0u8; (w * h * 4) as usize];
        let mut again = vec![0u8; (w * h * 4) as usize];

        gpu.render_frame(&mut scene, &desc, &both, &ov, &mut first).unwrap();
        assert_eq!(gpu.outline_mask_passes, 1, "The first frame draws the mask");
        // A lit sphere with a purple rim: the outline must be there before it can be reused.
        let rim = (0..w as usize).filter(|&x| {
            let px = &first[((h as usize / 2) * w as usize + x) * 4..][..4];
            px[2] > 100 && px[0] > 150 && px[1] < 140
        });
        assert!(rim.count() > 0, "The selected sphere must show its outline");

        // Same camera, same shape: as during a paint stroke. The mask texture is kept.
        for _ in 0..3 {
            gpu.render_frame(&mut scene, &desc, &both, &ov, &mut again).unwrap();
            assert_eq!(first, again, "A frame with the kept mask must match the frame that drew it");
        }
        assert_eq!(gpu.outline_mask_passes, 1, "An unchanged view must not redraw the mask");

        // A texture upload is not a shape change.
        let pixels = vec![0xff80_8080u32; 64 * 64];
        assert!(gpu.upload_texture_bgra(77, 64, 64, &pixels, 1));
        gpu.render_frame(&mut scene, &desc, &both, &ov, &mut again).unwrap();
        assert_eq!(gpu.outline_mask_passes, 1);

        // Moving the camera redraws it.
        let orbit = test_frame_desc(w, h, [1.2, 0.4, 3.0]);
        gpu.render_frame(&mut scene, &orbit, &both, &ov, &mut again).unwrap();
        assert_eq!(gpu.outline_mask_passes, 2);

        // Sculpting the selected mesh redraws it.
        {
            let mesh = scene.get_mut(mesh_id).unwrap();
            mesh.set_mode(dittomesh_core::MeshMode::Sculpt);
            mesh.begin_sculpt_stroke(dittomesh_core::BrushKind::Draw, [0.0, 0.0, 1.0]);
            let dab = dittomesh_core::BrushParams { radius: 0.4, strength: 1.0, ..Default::default() };
            assert!(mesh.sculpt_dab([0.0, 0.0, 1.0], [0.0, 0.0, 1.0], dab).modified_vertices > 0);
            mesh.end_sculpt_stroke();
        }
        gpu.render_frame(&mut scene, &orbit, &both, &ov, &mut again).unwrap();
        assert_eq!(gpu.outline_mask_passes, 3);
        gpu.render_frame(&mut scene, &orbit, &both, &ov, &mut again).unwrap();
        assert_eq!(gpu.outline_mask_passes, 3);

        // Selecting another mesh redraws it, and so does a new viewport size.
        let swapped = [draw(mesh_id, 0), draw(other_id, 1)];
        gpu.render_frame(&mut scene, &orbit, &swapped, &ov, &mut again).unwrap();
        assert_eq!(gpu.outline_mask_passes, 4);
        let bigger = test_frame_desc(160, 120, [1.2, 0.4, 3.0]);
        let mut big = vec![0u8; 160 * 120 * 4];
        gpu.render_frame(&mut scene, &bigger, &swapped, &ov, &mut big).unwrap();
        assert_eq!(gpu.outline_mask_passes, 5);
    }

    #[test]
    fn cached_overlay_generations_skip_cpu_hashing_and_uploads_on_orbit() {
        let mut gpu = GpuViewport::new().expect("Expected Vulkan or Metal GPU adapter");
        let mut scene = Scene::new();
        let mesh_id = scene.add_mesh(dittomesh_core::primitives::make_icosphere(1.0, 2));
        let draws = [GpuMeshDraw {
            mesh_id,
            selected: 1,
            opacity: 1.0,
            slots_ptr: std::ptr::null(),
            slot_count: 0,
            _pad: 0,
        }];
        let mut line_verts = Vec::with_capacity(400 * 7);
        for i in 0..200 {
            let x = (i as f32) * 0.005 - 0.5;
            line_verts.extend_from_slice(&[x, -0.5, 0.0, 0.8, 0.4, 1.0, 1.0]);
            line_verts.extend_from_slice(&[x, 0.5, 0.0, 0.8, 0.4, 1.0, 1.0]);
        }
        let ov = GpuOverlayDesc {
            depth_line_verts: line_verts.as_ptr(),
            depth_line_vert_count: 400,
            ..Default::default()
        };
        gpu.set_overlay_generations(GpuOverlayGenerations {
            depth_lines_gen: 0x1234_5678,
            ..Default::default()
        });
        let mut out = vec![0u8; 128 * 128 * 4];
        let desc0 = test_frame_desc(128, 128, [0.0, 0.0, 3.2]);
        gpu.render_frame(&mut scene, &desc0, &draws, &ov, &mut out).unwrap();

        gpu.reset_stats();
        for step in 1..=10 {
            let angle = (step as f32) * 0.15;
            let eye = [angle.sin() * 3.2, 0.4, angle.cos() * 3.2];
            let desc = test_frame_desc(128, 128, eye);
            gpu.render_frame(&mut scene, &desc, &draws, &ov, &mut out).unwrap();
        }
        let st = gpu.stats();
        assert_eq!(st.vbo_bytes_uploaded, 0, "Orbit must upload 0 VBO bytes");
        assert_eq!(st.ibo_uploads, 0, "Orbit must upload 0 IBOs");
        assert_eq!(st.overlay_hash_bytes, 0, "Cached overlay generation must hash 0 bytes");
        assert_eq!(st.overlay_upload_bytes, 0, "Cached overlay generation must upload 0 bytes");
        assert_eq!(st.overlay_upload_count, 0, "Cached overlay generation must perform 0 uploads");
        assert_eq!(st.mesh_bg_creates, 0, "Orbit must create 0 new bind groups");
    }

    #[test]
    fn take_ready_frame_delivers_the_in_flight_frame_without_waiting_or_drawing() {
        let Ok(mut gpu) = GpuViewport::new() else {
            return;
        };
        let mut scene = Scene::new();
        let mesh_id = scene.add_mesh(dittomesh_core::primitives::make_icosphere(1.0, 2));
        let draws =
            [GpuMeshDraw { mesh_id, selected: 0, opacity: 1.0, slots_ptr: std::ptr::null(), slot_count: 0, _pad: 0 }];
        let ov = GpuOverlayDesc::default();
        let (w, h) = (128u32, 128u32);
        let expected = (w * h * 4) as usize;
        let mut out = vec![0u8; expected];

        assert_eq!(gpu.take_ready_frame(&mut out).unwrap(), 0, "Nothing was drawn yet");

        let desc = test_frame_desc(w, h, [0.0, 0.0, 3.2]);
        assert_eq!(gpu.render_frame_pipelined(&mut scene, &desc, &draws, &ov, &mut out).unwrap(), 0);
        gpu.reset_stats();

        // The frame above is in flight. Harvest it by polling alone: no second draw, no blocking wait.
        let mut written = 0usize;
        for _ in 0..2000 {
            written = gpu.take_ready_frame(&mut out).unwrap();
            if written != 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(written, expected, "The in-flight frame must arrive without another draw");
        let center = ((h / 2) * w + (w / 2)) as usize * 4;
        assert!(out[center] > 20 || out[center + 1] > 20 || out[center + 2] > 20, "Harvested frame shows the lit sphere");
        let st = gpu.stats();
        assert_eq!(st.blocking_wait_count, 0, "Harvesting never waits on the GPU");
        assert_eq!(st.frames_read_back, 1);

        assert_eq!(gpu.take_ready_frame(&mut out).unwrap(), 0, "A frame is handed out once");
        assert_eq!(gpu.flush_readback(&mut out).unwrap(), 0, "Nothing is left in flight to flush");
        let mut small = vec![0u8; 16];
        assert!(gpu.take_ready_frame(&mut small).is_err(), "A buffer smaller than the frame is refused");
    }

    #[test]
    fn pipelined_async_readback_zero_wait_steady_state_and_delayed_backpressure_stall_recovery() {
        let mut gpu = GpuViewport::new().expect("Expected Vulkan or Metal GPU adapter");
        let mut scene = Scene::new();
        let mesh_id = scene.add_mesh(dittomesh_core::primitives::make_icosphere(1.0, 2));
        let draws = [GpuMeshDraw {
            mesh_id,
            selected: 0,
            opacity: 1.0,
            slots_ptr: std::ptr::null(),
            slot_count: 0,
            _pad: 0,
        }];
        let ov = GpuOverlayDesc::default();
        let w = 128u32;
        let h = 128u32;
        let expected = (w * h * 4) as usize;
        let mut out = vec![0u8; expected];

        // 1. Steady-state interactive pipelined stream: allow each GPU copy to finish asynchronously
        // between submits without Maintain::Wait, proving 0 blocking waits!
        gpu.reset_stats();
        let mut delivered = 0usize;
        for step in 0..6 {
            let angle = (step as f32) * 0.2;
            let desc = test_frame_desc(w, h, [angle.sin() * 3.2, 0.2, angle.cos() * 3.2]);
            let written = gpu.render_frame_pipelined(&mut scene, &desc, &draws, &ov, &mut out).unwrap();
            if written == expected {
                delivered += 1;
                let center = ((h / 2) * w + (w / 2)) as usize * 4;
                assert!(
                    out[center] > 20 || out[center + 1] > 20 || out[center + 2] > 20,
                    "Pipelined frame must render lit sphere at center"
                );
            }
            // Non-blocking poll spin (capped) to emulate CPU work between interactive frames.
            for _ in 0..200 {
                gpu.device.poll(wgpu::Maintain::Poll);
                gpu.advance_pending_slots().unwrap();
                if gpu.targets.as_ref().is_some_and(|t| t.readback_slots.iter().any(|s| s.is_ready())) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        assert!(delivered >= 4, "Expected steady-state pipelined frames delivered without blocking, got {delivered}");
        assert_eq!(
            gpu.stats().blocking_wait_count,
            0,
            "Steady-state pipelined streaming must have 0 blocking waits"
        );
        let flushed = gpu.flush_readback(&mut out).unwrap();
        assert_eq!(flushed, expected, "flush_readback must deliver the final in-flight frame");

        // 2. Delayed readback backpressure test: keep BOTH staging slots Pending so the 3rd submit
        // must stall exactly once (blocking_wait_count == 1), read back valid pixels, and stay sound!
        gpu.reset_stats();
        gpu.defer_async_poll_for_test = true;
        let desc = test_frame_desc(w, h, [0.0, 0.0, 3.2]);
        let w1 = gpu.render_frame_pipelined(&mut scene, &desc, &draws, &ov, &mut out).unwrap();
        assert_eq!(w1, 0, "Frame 1 enters slot 0 with nothing ready yet");
        assert_eq!(gpu.stats().blocking_wait_count, 0);

        let w2 = gpu.render_frame_pipelined(&mut scene, &desc, &draws, &ov, &mut out).unwrap();
        assert_eq!(w2, 0, "Frame 2 enters slot 1 while slot 0 is still delayed");
        assert_eq!(gpu.stats().blocking_wait_count, 0);

        out.fill(0);
        let w3 = gpu.render_frame_pipelined(&mut scene, &desc, &draws, &ov, &mut out).unwrap();
        assert_eq!(w3, expected, "Frame 3 with both slots occupied must wait & return oldest completed slot");
        assert_eq!(
            gpu.stats().blocking_wait_count,
            1,
            "Delayed double-slot occupation must register exactly 1 blocking wait"
        );
        let center = ((h / 2) * w + (w / 2)) as usize * 4;
        assert!(
            out[center] > 20 || out[center + 1] > 20 || out[center + 2] > 20,
            "Backpressure-recovered frame must contain valid lit sphere pixels"
        );

        // 3. Mid-flight resize while a staging slot is still Pending must safely drain & reallocate.
        gpu.defer_async_poll_for_test = false;
        let desc_resized = test_frame_desc(160, 120, [0.0, 0.0, 3.2]);
        let mut out_resized = vec![0u8; 160 * 120 * 4];
        gpu.render_frame_pipelined(&mut scene, &desc_resized, &draws, &ov, &mut out_resized).unwrap();
        let flushed_resized = gpu.flush_readback(&mut out_resized).unwrap();
        assert_eq!(flushed_resized, 160 * 120 * 4);
    }

    #[test]
    fn vulkan_or_metal_studio_pbr_renders_height_relief_and_solos_height_and_opacity() {
        let Ok(mut gpu) = GpuViewport::new() else {
            return;
        };
        let mut scene = Scene::new();
        let mut sph = dittomesh_core::primitives::make_uv_sphere(1.0, 32, 24);
        sph.ensure_ray_bvh();
        let id = scene.add_mesh(sph);

        let mut stack = dittomesh_core::MaterialLayerStack::new(512, 512);
        stack.add_fill_layer("Base", [0.65, 0.65, 0.68, 1.0], 0.0, 0.42, 0.5);
        let pl = stack.add_paint_layer("Paint");
        let brush = dittomesh_core::MultiChannelBrush {
            channels: dittomesh_core::PbrChannelMask::HEIGHT,
            height: 1.0,
            radius: 0.35,
            strength: 1.0,
            falloff: dittomesh_core::FalloffCurve::Smooth,
            ..Default::default()
        };
        let mesh_ref = scene.get(id).unwrap();
        assert!(stack.paint_3d_material_ribbon(mesh_ref, pl, &[[0.0, 0.0, 1.0]], brush, None, 1.0, [0.0; 3], 1, 1, false) > 0);
        stack.evaluate_full();

        let count = 512 * 512;
        let mut base = vec![0u32; count];
        let mut aorm = vec![0u32; count];
        let mut nrm = vec![0u32; count];
        let mut em = vec![0u32; count];
        stack.pack_dirty_pbr_argb_flipped(&mut base, &mut aorm, Some(&mut nrm), Some(&mut em), true);

        // Give top half of base texture alpha=0 to verify Opacity solo renders 0 instead of discarding.
        for i in 0..(count / 2) {
            base[i] &= 0x00FF_FFFF;
        }

        assert!(gpu.upload_texture_bgra(101, 512, 512, &base, 1));
        assert!(gpu.upload_texture_bgra(102, 512, 512, &aorm, 1));
        assert!(gpu.upload_texture_bgra(103, 512, 512, &nrm, 1));
        assert!(gpu.upload_texture_bgra(104, 512, 512, &em, 1));

        let (w, h) = (160u32, 160u32);
        let ov = GpuOverlayDesc::default();

        // 1. Studio PBR with vs without height-derived normal map must show clear bump shading delta.
        let mut base_opaque = base.clone();
        for p in &mut base_opaque {
            *p |= 0xFF00_0000;
        }
        assert!(gpu.upload_texture_bgra(105, 512, 512, &base_opaque, 1));

        let slot_flat = GpuMaterialSlot {
            base_tex_key: 105,
            aorm_tex_key: 102,
            emissive_tex_key: 104,
            normal_tex_key: 0,
            openpbr_tex_key: 0,
            udim_cols: 1,
            udim_rows: 1,
        };
        let slot_bump = GpuMaterialSlot {
            normal_tex_key: 103,
            ..slot_flat
        };
        let draw_flat = [GpuMeshDraw { mesh_id: id, selected: 0, opacity: 1.0, slots_ptr: &slot_flat, slot_count: 1, _pad: 0 }];
        let draw_bump = [GpuMeshDraw { mesh_id: id, selected: 0, opacity: 1.0, slots_ptr: &slot_bump, slot_count: 1, _pad: 0 }];

        let mut desc = test_frame_desc(w, h, [0.0, 0.0, 3.0]);
        desc.show_grid = 0;
        desc.shading_mode = 0; // StudioPbr
        desc.channel_solo = 0; // Lit
        let mut out_flat = vec![0u8; (w * h * 4) as usize];
        let mut out_bump = vec![0u8; (w * h * 4) as usize];
        gpu.render_frame(&mut scene, &desc, &draw_flat, &ov, &mut out_flat).unwrap();
        gpu.render_frame(&mut scene, &desc, &draw_bump, &ov, &mut out_bump).unwrap();

        let mut max_bump_delta = 0i32;
        for i in (0..out_flat.len()).step_by(4) {
            let d = (out_bump[i + 2] as i32 - out_flat[i + 2] as i32).abs();
            max_bump_delta = max_bump_delta.max(d);
        }
        assert!(
            max_bump_delta >= 18,
            "Studio PBR height map must produce strong bump shading contrast (max_delta={max_bump_delta})"
        );

        // 2. Height channel solo (solo = 7) must display painted height bump brighter than neutral 0.5.
        desc.channel_solo = 7;
        let mut out_ht = vec![0u8; (w * h * 4) as usize];
        gpu.render_frame(&mut scene, &desc, &draw_bump, &ov, &mut out_ht).unwrap();
        let center_idx = ((h / 2) * w + (w / 2)) as usize * 4;
        let edge_idx = ((h / 2) * w + (w / 2) + 32) as usize * 4;
        let center_ht = out_ht[center_idx + 2];
        let edge_ht = out_ht[edge_idx + 2];
        assert!(
            center_ht > edge_ht + 40,
            "Height solo must render painted bump brighter than neutral fill (center={center_ht}, edge={edge_ht})"
        );

        // 3. Opacity channel solo (solo = 8) must render alpha=0 pixels black instead of discarding.
        let slot_alpha = GpuMaterialSlot {
            base_tex_key: 101,
            ..slot_bump
        };
        let draw_alpha = [GpuMeshDraw { mesh_id: id, selected: 0, opacity: 1.0, slots_ptr: &slot_alpha, slot_count: 1, _pad: 0 }];
        desc.channel_solo = 8;
        let mut out_op = vec![0u8; (w * h * 4) as usize];
        gpu.render_frame(&mut scene, &desc, &draw_alpha, &ov, &mut out_op).unwrap();
        let top_idx = ((h / 2 - 24) * w + (w / 2)) as usize * 4;
        let bot_idx = ((h / 2 + 24) * w + (w / 2)) as usize * 4;
        assert!(
            out_op[top_idx + 2] < 10 && out_op[bot_idx + 2] > 240,
            "Opacity solo must render 0-alpha black and 1-alpha white (top={}, bot={})",
            out_op[top_idx + 2],
            out_op[bot_idx + 2]
        );
    }

    #[test]
    fn height_bump_is_zoom_invariant_and_negative_height_sinks() {
        let Ok(mut gpu) = GpuViewport::new() else {
            return;
        };
        let tex = 512u32;
        let count = (tex * tex) as usize;
        let mut scene = Scene::new();
        let mut flat = dittomesh_core::primitives::make_uv_sphere(1.0, 128, 96);
        flat.ensure_ray_bvh();

        // Positive height raises; negative height sinks — even with NO fill layer (neutral 0.5 baseline).
        let mut stack_pos = dittomesh_core::MaterialLayerStack::new(tex, tex);
        let pl_pos = stack_pos.add_paint_layer("PosHeight");
        let brush_pos = dittomesh_core::MultiChannelBrush {
            channels: dittomesh_core::PbrChannelMask::HEIGHT,
            height: 1.0,
            radius: 0.25,
            strength: 1.0,
            falloff: dittomesh_core::FalloffCurve::Smooth,
            ..Default::default()
        };
        assert!(stack_pos.paint_3d_material_ribbon(&flat, pl_pos, &[[0.0, 0.0, 1.0]], brush_pos, None, 1.0, [0.0; 3], 1, 1, false) > 0);
        stack_pos.evaluate_full();

        let mut stack_neg = dittomesh_core::MaterialLayerStack::new(tex, tex);
        let pl_neg = stack_neg.add_paint_layer("NegHeight");
        let brush_neg = dittomesh_core::MultiChannelBrush {
            height: 0.0,
            ..brush_pos
        };
        assert!(stack_neg.paint_3d_material_ribbon(&flat, pl_neg, &[[0.0, 0.0, 1.0]], brush_neg, None, 1.0, [0.0; 3], 1, 1, false) > 0);
        stack_neg.evaluate_full();

        let mut displaced_pos = flat.clone();
        assert!(stack_pos.displace_mesh_from_height(&mut displaced_pos, 0.20, 0.5) > 0);
        let flat_id = scene.add_mesh(flat);
        let disp_id = scene.add_mesh(displaced_pos);

        let mut base = vec![0u32; count];
        let mut aorm = vec![0u32; count];
        let mut nrm_pos = vec![0u32; count];
        let mut nrm_neg = vec![0u32; count];
        stack_pos.pack_dirty_pbr_argb_flipped(&mut base, &mut aorm, Some(&mut nrm_pos), None, true);
        let mut base_n = vec![0u32; count];
        let mut aorm_n = vec![0u32; count];
        stack_neg.pack_dirty_pbr_argb_flipped(&mut base_n, &mut aorm_n, Some(&mut nrm_neg), None, true);

        assert!(gpu.upload_texture_bgra(401, tex, tex, &base, 1));
        assert!(gpu.upload_texture_bgra(402, tex, tex, &aorm, 1));
        assert!(gpu.upload_texture_bgra(403, tex, tex, &nrm_pos, 1));
        assert!(gpu.upload_texture_bgra(404, tex, tex, &nrm_neg, 1));

        let (w, h) = (160u32, 160u32);
        let ov = GpuOverlayDesc::default();
        let luma = |img: &[u8], i: usize| img[i * 4] as f32 + img[i * 4 + 1] as f32 + img[i * 4 + 2] as f32;

        // 1) Close-up zoom (eye at z=1.18, very small dpdx/duv!) MUST NOT vanish!
        let desc_close = test_frame_desc(w, h, [0.0, 0.0, 1.18]);
        let desc_mid = test_frame_desc(w, h, [0.0, 0.0, 2.8]);
        let mut render = |mesh_id: u64, normal_key: u64, desc: &GpuFrameDesc| {
            let s = GpuMaterialSlot {
                base_tex_key: 401,
                aorm_tex_key: 402,
                emissive_tex_key: 0,
                normal_tex_key: normal_key,
                openpbr_tex_key: 0,
                udim_cols: 1,
                udim_rows: 1,
            };
            let draws = [GpuMeshDraw { mesh_id, selected: 0, opacity: 1.0, slots_ptr: &s, slot_count: 1, _pad: 0 }];
            let mut out = vec![0u8; (w * h * 4) as usize];
            gpu.render_frame(&mut scene, desc, &draws, &ov, &mut out).unwrap();
            out
        };

        let close_flat = render(flat_id, 0, &desc_close);
        let close_pos = render(flat_id, 403, &desc_close);
        let close_max_delta = (0..(w * h) as usize)
            .map(|i| (luma(&close_pos, i) - luma(&close_flat, i)).abs())
            .fold(0.0f32, f32::max);
        assert!(
            close_max_delta > 45.0,
            "Close-up zoom height bump must stay crisp and never vanish (close_max_delta={close_max_delta})"
        );

        // 2) Positive raises (dot > 0 vs raised displacement) and Negative sinks (dot < 0 vs raised displacement).
        let mid_flat = render(flat_id, 0, &desc_mid);
        let mid_pos = render(flat_id, 403, &desc_mid);
        let mid_neg = render(flat_id, 404, &desc_mid);
        let mid_real = render(disp_id, 0, &desc_mid);
        let (cx, cy, r) = (w as i32 / 2, h as i32 / 2, (w as i32) / 5);
        let (mut dot_pos, mut dot_neg) = (0.0f64, 0.0f64);
        for y in (cy - r)..(cy + r) {
            for x in (cx - r)..(cx + r) {
                let i = (y as u32 * w + x as u32) as usize;
                let d_real = (luma(&mid_real, i) - luma(&mid_flat, i)) as f64;
                dot_pos += (luma(&mid_pos, i) - luma(&mid_flat, i)) as f64 * d_real;
                dot_neg += (luma(&mid_neg, i) - luma(&mid_flat, i)) as f64 * d_real;
            }
        }
        assert!(dot_pos > 0.0, "Positive height must shade raised (dot_pos={dot_pos})");
        assert!(dot_neg < 0.0, "Negative height must shade sunken (dot_neg={dot_neg})");
    }

    #[test]
    fn live_gpu_height_displacement_shifts_mesh_silhouette_and_respects_toggle() {
        let Ok(mut gpu) = GpuViewport::new() else {
            return;
        };
        let mut scene = Scene::new();
        let mut sph = dittomesh_core::primitives::make_uv_sphere(1.0, 64, 48);
        sph.ensure_ray_bvh();
        let id = scene.add_mesh(sph);

        let tex = 64u32;
        let count = (tex * tex) as usize;
        // Neutral 0.5 -> alpha = 128, raised 1.0 -> alpha = 255, sunken 0.0 -> alpha = 0.
        let base = vec![0xFF_B0_B4_BCu32; count];
        let aorm_neutral = vec![(128u32 << 24) | 0x00_FF_7A_00u32; count];
        let aorm_raised = vec![(255u32 << 24) | 0x00_FF_7A_00u32; count];
        let aorm_sunken = vec![(0u32 << 24) | 0x00_FF_7A_00u32; count];
        assert!(gpu.upload_texture_bgra(501, tex, tex, &base, 1));
        assert!(gpu.upload_texture_bgra(502, tex, tex, &aorm_neutral, 1));
        assert!(gpu.upload_texture_bgra(503, tex, tex, &aorm_raised, 1));
        assert!(gpu.upload_texture_bgra(504, tex, tex, &aorm_sunken, 1));

        let (w, h) = (160u32, 160u32);
        let ov = GpuOverlayDesc::default();
        let bg = [0.02f32, 0.02, 0.02, 1.0];
        let count_foreground = |aorm_key: u64, disp_scale: f32, gpu: &mut GpuViewport, scene: &mut Scene| -> usize {
            let slot = GpuMaterialSlot {
                base_tex_key: 501,
                aorm_tex_key: aorm_key,
                emissive_tex_key: 0,
                normal_tex_key: 0,
                openpbr_tex_key: 0,
                udim_cols: 1,
                udim_rows: 1,
            };
            let draws = [GpuMeshDraw {
                mesh_id: id,
                selected: 0,
                opacity: 1.0,
                slots_ptr: &slot,
                slot_count: 1,
                _pad: 0,
            }];
            let mut desc = test_frame_desc(w, h, [0.0, 0.0, 3.6]);
            desc.show_grid = 0;
            desc.top_color = bg;
            desc.bottom_color = bg;
            desc.shading_mode = pack_shading_and_displacement(0, disp_scale);
            let mut out = vec![0u8; (w * h * 4) as usize];
            gpu.render_frame(scene, &desc, &draws, &ov, &mut out).unwrap();
            (0..(w * h) as usize)
                .filter(|&i| out[i * 4] > 20 || out[i * 4 + 1] > 20 || out[i * 4 + 2] > 20)
                .count()
        };

        let px_off = count_foreground(503, 0.0, &mut gpu, &mut scene);
        let px_neutral = count_foreground(502, 0.12, &mut gpu, &mut scene);
        let px_raised = count_foreground(503, 0.12, &mut gpu, &mut scene);
        let px_sunken = count_foreground(504, 0.12, &mut gpu, &mut scene);

        assert_eq!(
            px_neutral, px_off,
            "Neutral 0.5 height with displacement ON must leave silhouette unchanged (neutral={px_neutral}, off={px_off})"
        );
        assert!(
            px_raised > px_off + 300,
            "Positive height (1.0) with displacement ON must expand silhouette outward (raised={px_raised}, off={px_off})"
        );
        assert!(
            px_sunken + 300 < px_off,
            "Negative height (0.0) with displacement ON must shrink silhouette inward (sunken={px_sunken}, off={px_off})"
        );
    }

    fn look_at_persp(eye: [f32; 3], target: [f32; 3], up: [f32; 3], aspect: f32) -> [f32; 16] {
        let f = norm([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
        let s = norm(cross(f, up));
        let u = cross(s, f);
        let view = [
            s[0], u[0], -f[0], 0.0,
            s[1], u[1], -f[1], 0.0,
            s[2], u[2], -f[2], 0.0,
            -dot(s, eye), -dot(u, eye), dot(f, eye), 1.0,
        ];
        let fov = 45.0f32.to_radians();
        let t = 1.0 / (fov * 0.5).tan();
        let near = 0.05f32;
        let far = 100.0f32;
        let proj = [
            t / aspect, 0.0, 0.0, 0.0,
            0.0, t, 0.0, 0.0,
            0.0, 0.0, (far + near) / (near - far), -1.0,
            0.0, 0.0, (2.0 * far * near) / (near - far), 0.0,
        ];
        mul_mat4(proj, view)
    }

    fn dot(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
    fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    }
    fn norm(a: [f32; 3]) -> [f32; 3] {
        let l = dot(a, a).sqrt().max(1e-8);
        [a[0] / l, a[1] / l, a[2] / l]
    }
    fn mul_mat4(a: [f32; 16], b: [f32; 16]) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        for c in 0..4 {
            for r in 0..4 {
                out[c * 4 + r] = a[r] * b[c * 4]
                    + a[4 + r] * b[c * 4 + 1]
                    + a[8 + r] * b[c * 4 + 2]
                    + a[12 + r] * b[c * 4 + 3];
            }
        }
        out
    }
}
