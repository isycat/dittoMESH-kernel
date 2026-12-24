//! Resident GPU uniform structs, mesh VBO/IBO cache, PBR texture cache, and render targets.

use std::borrow::Cow;
use std::collections::HashMap;
use std::mem::size_of;
use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use dittomesh_core::dirty::DirtyRange;
use dittomesh_core::zig_ffi::MoonshineVertex48;
use dittomesh_core::Mesh;
use dittomesh_core::scene::MeshMode;

pub const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8Unorm;
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth24Plus;
pub const OUTLINE_MASK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
pub const BLOOM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct BackdropUniforms {
    pub top_color: [f32; 4],
    pub bottom_color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MeshUniforms {
    pub view_proj: [f32; 16],
    pub camera_view_dir_ortho: [f32; 4],
    pub camera_right_shading: [f32; 4],
    pub camera_up_solo: [f32; 4],
    pub camera_pos_opacity: [f32; 4],
    pub tex_flags: [i32; 4],
    pub udim_grid: [i32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GridUniforms {
    pub view_proj: [f32; 16],
    pub eye_ortho: [f32; 4],
    pub fwd_distance: [f32; 4],
    pub right_minor_step: [f32; 4],
    pub up_fade_radius: [f32; 4],
    pub half_size_center_xz: [f32; 4],
    pub line_color: [f32; 4],
    pub axis_x_color: [f32; 4],
    pub axis_z_color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct OutlineCompUniforms {
    pub outline_color: [f32; 4],
    pub texel_size: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct OverlayUniforms {
    pub view_proj: [f32; 16],
    pub viewport_bias: [f32; 4],
    pub camera_view_dir: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct EmissiveUniforms {
    pub view_proj: [f32; 16],
    pub flags: [i32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct BlurUniforms {
    pub step_intensity: [f32; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct MaterialRun {
    pub slot: u32,
    pub first_index: u32,
    pub index_count: u32,
}

pub struct GpuMeshBuffers {
    pub vertex_buf: wgpu::Buffer,
    pub vertex_cap_bytes: u64,
    pub vertex_count: u32,
    pub index_buf: wgpu::Buffer,
    pub index_cap_bytes: u64,
    pub tri_count: u32,
    pub runs: Vec<MaterialRun>,
    pub geom_gen: u64,
    pub topo_gen: u64,
    pub attr_gen: u64,
    /// State of the surface cache these buffers hold, see `SurfaceRenderCache::signature`.
    pub signature: [u64; 6],
    /// Whether the mesh was in Sculpt mode, which orders the vertices in another way.
    pub sculpted: bool,
}

/// Room left after the contents of a buffer that is being patched, so that a mesh which grows by a
/// few triangles per sculpt step does not get a new buffer each time: a quarter more, at least 64 KiB.
fn with_headroom(bytes: u64) -> u64 {
    (bytes + (bytes / 4).max(64 * 1024)).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
}

/// Sends the given ranges of `data` to `buffer` and returns the bytes sent. `T` has no padding
/// (48-byte vertices and `u32` indices), so its bytes can be sent as they are.
fn write_ranges<T: Copy>(queue: &wgpu::Queue, buffer: &wgpu::Buffer, data: &[T], ranges: &[DirtyRange]) -> u64 {
    let mut sent = 0u64;
    for r in ranges {
        let start = (r.start as usize).min(data.len());
        let end = (start + r.count as usize).min(data.len());
        if end > start {
            let part = &data[start..end];
            let bytes = unsafe { std::slice::from_raw_parts(part.as_ptr().cast::<u8>(), std::mem::size_of_val(part)) };
            queue.write_buffer(buffer, (start * size_of::<T>()) as u64, bytes);
            sent += bytes.len() as u64;
        }
    }
    sent
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GpuMeshSyncStats {
    pub vbo_bytes: u64,
    pub ibo_bytes: u64,
    pub partial_vbo_upload: bool,
    pub full_vbo_upload: bool,
    pub ibo_upload: bool,
    /// Only the changed parts of the buffers were sent after a topology change.
    pub patched: bool,
}

impl GpuMeshBuffers {
    pub fn sync_from_mesh(
        cache: &mut HashMap<u64, GpuMeshBuffers>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh_id: u64,
        mesh: &mut Mesh,
    ) -> GpuMeshSyncStats {
        let mut stats = GpuMeshSyncStats::default();
        let mut sc = std::mem::take(&mut mesh.surface_cache);
        sc.sync_with_modifiers(mesh);
        mesh.clear_gpu_dirty_ranges();
        let mod_salt = mesh.modifiers.revision;
        let ggen = mesh.dirty.geometry_generation ^ mod_salt.rotate_left(29);
        let tgen = mesh.dirty.topology_generation ^ mod_salt.rotate_left(13);
        let agen = mesh.dirty.attribute_generation;
        let sculpted = mesh.mode == MeshMode::Sculpt;

        let vert_count = sc.vertices.len() as u32;
        let tri_count = (sc.tri_indices.len() / 3) as u32;
        let vert_bytes_len = (sc.vertices.len() * size_of::<MoonshineVertex48>()) as u64;
        let idx_bytes_len = (sc.tri_indices.len() * size_of::<u32>()) as u64;

        if vert_count == 0 || tri_count == 0 {
            sc.dirty_render_full = false;
            sc.dirty_render_ranges.clear();
            sc.patch.clear();
            mesh.surface_cache = sc;
            cache.remove(&mesh_id);
            return stats;
        }

        // After a topology change the cache may know exactly which parts of the buffers differ from
        // what was last sent here (a sculpt step with dynamic topology). Send only those, when the mesh
        // is drawn as one run of indices in cache order and still fits its buffers.
        let patchable = cache.get(&mesh_id).is_some_and(|entry| {
            sc.patch_from(entry.signature).is_some()
                && entry.sculpted == sculpted
                && entry.runs.len() == 1
                && sc.tri_material_slots.iter().all(|&slot| slot == entry.runs[0].slot)
        });
        let fits = cache
            .get(&mesh_id)
            .is_some_and(|entry| vert_bytes_len <= entry.vertex_cap_bytes && idx_bytes_len <= entry.index_cap_bytes);
        if patchable && fits {
            if let Some(entry) = cache.get_mut(&mesh_id) {
                stats.vbo_bytes = write_ranges(queue, &entry.vertex_buf, &sc.vertices, &sc.patch.vertex_ranges);
                stats.ibo_bytes = write_ranges(queue, &entry.index_buf, &sc.tri_indices, &sc.patch.index_ranges);
                stats.partial_vbo_upload = stats.vbo_bytes > 0;
                stats.patched = true;
                entry.vertex_count = vert_count;
                entry.tri_count = tri_count;
                entry.runs[0].index_count = tri_count * 3;
                entry.geom_gen = ggen;
                entry.topo_gen = tgen;
                entry.attr_gen = agen;
                entry.signature = sc.signature();
            }
            sc.dirty_render_full = false;
            sc.dirty_render_ranges.clear();
            sc.patch.clear();
            mesh.surface_cache = sc;
            return stats;
        }

        let needs_full = match cache.get(&mesh_id) {
            None => true,
            Some(entry) => {
                entry.topo_gen != tgen
                    || entry.attr_gen != agen
                    || entry.sculpted != sculpted
                    || entry.vertex_count != vert_count
                    || entry.tri_count != tri_count
                    || !fits
            }
        };

        let vert_raw: &[u8] = unsafe {
            std::slice::from_raw_parts(sc.vertices.as_ptr() as *const u8, vert_bytes_len as usize)
        };

        if needs_full {
            let (sorted_indices, runs) = build_material_runs(&sc.tri_indices, &sc.tri_material_slots);
            let idx_raw: &[u8] = bytemuck::cast_slice(&sorted_indices);
            // Buffers with room for the whole mesh are kept. New ones are made to measure, except for a
            // mesh that is being patched and outgrew its buffers: those leave room for the next steps.
            let kept = cache.remove(&mesh_id).filter(|_| fits);
            let (vertex_buf, v_cap, index_buf, i_cap) = match kept {
                Some(entry) => (entry.vertex_buf, entry.vertex_cap_bytes, entry.index_buf, entry.index_cap_bytes),
                None => {
                    let (v_cap, i_cap) = if patchable {
                        (with_headroom(vert_bytes_len), with_headroom(idx_bytes_len))
                    } else {
                        (vert_bytes_len.max(48), idx_bytes_len.max(12))
                    };
                    let new_buffer = |label, size, usage| {
                        device.create_buffer(&wgpu::BufferDescriptor {
                            label: Some(label),
                            size,
                            usage: usage | wgpu::BufferUsages::COPY_DST,
                            mapped_at_creation: false,
                        })
                    };
                    (
                        new_buffer("dittomesh_vbo", v_cap, wgpu::BufferUsages::VERTEX),
                        v_cap,
                        new_buffer("dittomesh_ibo", i_cap, wgpu::BufferUsages::INDEX),
                        i_cap,
                    )
                }
            };
            queue.write_buffer(&vertex_buf, 0, vert_raw);
            queue.write_buffer(&index_buf, 0, idx_raw);

            stats.vbo_bytes = vert_bytes_len;
            stats.ibo_bytes = idx_raw.len() as u64;
            stats.full_vbo_upload = true;
            stats.ibo_upload = true;

            cache.insert(
                mesh_id,
                GpuMeshBuffers {
                    vertex_buf,
                    vertex_cap_bytes: v_cap,
                    vertex_count: vert_count,
                    index_buf,
                    index_cap_bytes: i_cap,
                    tri_count,
                    runs,
                    geom_gen: ggen,
                    topo_gen: tgen,
                    attr_gen: agen,
                    signature: sc.signature(),
                    sculpted,
                },
            );
        } else if let Some(entry) = cache.get_mut(&mesh_id) {
            if entry.geom_gen != ggen || sc.dirty_render_full || !sc.dirty_render_ranges.is_empty() {
                if !sc.dirty_render_full && !sc.dirty_render_ranges.is_empty() {
                    let stride = size_of::<MoonshineVertex48>();
                    for r in &sc.dirty_render_ranges {
                        let start = (r.start as usize).min(sc.vertices.len());
                        let end = (start + r.count as usize).min(sc.vertices.len());
                        if end > start {
                            let byte_off = (start * stride) as u64;
                            let byte_end = end * stride;
                            let slice = &vert_raw[byte_off as usize..byte_end];
                            queue.write_buffer(&entry.vertex_buf, byte_off, slice);
                            stats.vbo_bytes += slice.len() as u64;
                            stats.partial_vbo_upload = true;
                        }
                    }
                } else {
                    queue.write_buffer(&entry.vertex_buf, 0, vert_raw);
                    stats.vbo_bytes = vert_bytes_len;
                    stats.full_vbo_upload = true;
                }
                entry.geom_gen = ggen;
            }
            entry.signature = sc.signature();
        }

        sc.dirty_render_full = false;
        sc.dirty_render_ranges.clear();
        sc.patch.clear();
        mesh.surface_cache = sc;
        stats
    }
}

fn build_material_runs<'a>(tri_indices: &'a [u32], tri_slots: &[u32]) -> (Cow<'a, [u32]>, Vec<MaterialRun>) {
    let tc = tri_indices.len() / 3;
    if tc == 0 {
        return (Cow::Borrowed(&[]), Vec::new());
    }
    let has_multi_slot = tri_slots.len() == tc && tri_slots.iter().any(|&s| s != tri_slots[0]);
    if !has_multi_slot {
        let slot = tri_slots.first().copied().unwrap_or(0);
        return (
            Cow::Borrowed(tri_indices),
            vec![MaterialRun {
                slot,
                first_index: 0,
                index_count: (tc * 3) as u32,
            }],
        );
    }

    let mut order: Vec<usize> = (0..tc).collect();
    order.sort_by_key(|&t| tri_slots[t]);

    let mut sorted = Vec::with_capacity(tc * 3);
    let mut runs = Vec::new();
    let mut cur_slot = tri_slots[order[0]];
    let mut run_start = 0u32;

    for t in order {
        let s = tri_slots[t];
        if s != cur_slot {
            let now = sorted.len() as u32;
            runs.push(MaterialRun {
                slot: cur_slot,
                first_index: run_start,
                index_count: now - run_start,
            });
            cur_slot = s;
            run_start = now;
        }
        let b = t * 3;
        sorted.push(tri_indices[b]);
        sorted.push(tri_indices[b + 1]);
        sorted.push(tri_indices[b + 2]);
    }
    let total = sorted.len() as u32;
    if total > run_start {
        runs.push(MaterialRun {
            slot: cur_slot,
            first_index: run_start,
            index_count: total - run_start,
        });
    }
    (Cow::Owned(sorted), runs)
}

pub struct GpuTextureEntry {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub width: u32,
    pub height: u32,
    pub revision: u64,
    pub alloc_gen: u64,
    /// Cached CPU mip pyramid for levels `1..mip_levels` so partial dirty-rect uploads cascade `level - 1 -> level` in O(dirty_rect).
    pub mip_levels_cpu: Vec<Vec<u32>>,
}

pub struct DefaultTextures {
    pub white: GpuTextureEntry,
    pub aorm: GpuTextureEntry,
    pub black: GpuTextureEntry,
    pub flat_normal: GpuTextureEntry,
    pub linear_sampler: wgpu::Sampler,
    tiled_material_sampler: wgpu::Sampler,
    udim_material_sampler: wgpu::Sampler,
}

impl DefaultTextures {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        // Bgra8Unorm byte order: [B, G, R, A] (matches little-endian 0xAARRGGBB u32!).
        let white = create_1x1_bgra(device, queue, "default_white", [255, 255, 255, 255]);
        // AORM: R=255 (AO=1), G=122 (rough=0.48), B=0 (metal=0), A=255 -> BGRA = [0, 122, 255, 255].
        let aorm = create_1x1_bgra(device, queue, "default_aorm", [0, 122, 255, 255]);
        let black = create_1x1_bgra(device, queue, "default_black", [0, 0, 0, 255]);
        // Tangent flat normal: R=128, G=128, B=255, A=255 -> BGRA = [255, 128, 128, 255].
        let flat_normal = create_1x1_bgra(device, queue, "default_normal", [255, 128, 128, 255]);

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("dittomesh_linear_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let material_sampler = |label, wrap| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                address_mode_u: wrap,
                address_mode_v: wrap,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::FilterMode::Linear,
                anisotropy_clamp: 4,
                ..Default::default()
            })
        };

        Self {
            white,
            aorm,
            black,
            flat_normal,
            linear_sampler,
            tiled_material_sampler: material_sampler("dittomesh_material_tiled", wgpu::AddressMode::Repeat),
            udim_material_sampler: material_sampler("dittomesh_material_udim", wgpu::AddressMode::ClampToEdge),
        }
    }

    /// A single texture repeats outside the unit square, as it does while painting and baking. A UDIM atlas does not.
    pub fn material_sampler(&self, repeats: bool) -> &wgpu::Sampler {
        if repeats { &self.tiled_material_sampler } else { &self.udim_material_sampler }
    }
}

fn create_1x1_bgra(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, bgra: [u8; 4]) -> GpuTextureEntry {
    let size = wgpu::Extent3d {
        width: 1,
        height: 1,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: COLOR_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &bgra,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        size,
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    GpuTextureEntry {
        texture,
        view,
        width: 1,
        height: 1,
        revision: 0,
        alloc_gen: 0,
        mip_levels_cpu: Vec::new(),
    }
}

pub const READBACK_RING_LEN: usize = 2;

pub enum ReadbackState {
    Idle,
    Pending(mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>),
    Ready,
}

pub struct ReadbackSlot {
    pub buf: wgpu::Buffer,
    pub state: ReadbackState,
    pub frame_seq: u64,
}

impl ReadbackSlot {
    pub fn is_idle(&self) -> bool {
        matches!(self.state, ReadbackState::Idle)
    }

    pub fn is_ready(&self) -> bool {
        matches!(self.state, ReadbackState::Ready)
    }

    pub fn is_pending(&self) -> bool {
        matches!(self.state, ReadbackState::Pending(_))
    }

    pub fn try_advance(&mut self) -> Result<bool, String> {
        let next = match &self.state {
            ReadbackState::Pending(rx) => match rx.try_recv() {
                Ok(Ok(())) => Some(Ok(())),
                Ok(Err(e)) => Some(Err(format!("GPU readback map failed: {e}"))),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => Some(Err("GPU readback channel closed".to_string())),
            },
            _ => return Ok(self.is_ready()),
        };
        if let Some(res) = next {
            match res {
                Ok(()) => {
                    self.state = ReadbackState::Ready;
                    Ok(true)
                }
                Err(msg) => {
                    self.state = ReadbackState::Idle;
                    Err(msg)
                }
            }
        } else {
            Ok(false)
        }
    }

    pub fn discard_if_ready(&mut self) {
        if matches!(self.state, ReadbackState::Ready) {
            self.buf.unmap();
            self.state = ReadbackState::Idle;
            self.frame_seq = 0;
        }
    }
}

pub struct FrameTargets {
    pub width: u32,
    pub height: u32,
    pub _msaa_color: Option<wgpu::Texture>,
    pub msaa_color_view: Option<wgpu::TextureView>,
    pub resolve_color: wgpu::Texture,
    pub resolve_color_view: wgpu::TextureView,
    pub _depth: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
    pub _outline_mask: wgpu::Texture,
    pub outline_mask_view: wgpu::TextureView,
    pub bloom_w: u32,
    pub bloom_h: u32,
    /// The emitted light itself, unblurred, so that the composite can add the halo alone.
    pub _bloom_glow: wgpu::Texture,
    pub bloom_glow_view: wgpu::TextureView,
    pub _bloom_a: wgpu::Texture,
    pub bloom_a_view: wgpu::TextureView,
    pub _bloom_b: wgpu::Texture,
    pub bloom_b_view: wgpu::TextureView,
    pub _bloom_depth: wgpu::Texture,
    pub bloom_depth_view: wgpu::TextureView,
    pub readback_slots: [ReadbackSlot; READBACK_RING_LEN],
    pub readback_bytes_per_row: u32,
}

impl FrameTargets {
    pub fn new(device: &wgpu::Device, width: u32, height: u32, sample_count: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };

        let resolve_color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viewport_resolve_color"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let resolve_color_view = resolve_color.create_view(&wgpu::TextureViewDescriptor::default());

        let (msaa_color, msaa_color_view) = if sample_count > 1 {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("viewport_msaa_color"),
                size: extent,
                mip_level_count: 1,
                sample_count,
                dimension: wgpu::TextureDimension::D2,
                format: COLOR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (Some(tex), Some(view))
        } else {
            (None, None)
        };

        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viewport_depth"),
            size: extent,
            mip_level_count: 1,
            sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());

        let outline_mask = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viewport_outline_mask"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: OUTLINE_MASK_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let outline_mask_view = outline_mask.create_view(&wgpu::TextureViewDescriptor::default());

        let bloom_w = (w / 4).max(1);
        let bloom_h = (h / 4).max(1);
        let bloom_extent = wgpu::Extent3d {
            width: bloom_w,
            height: bloom_h,
            depth_or_array_layers: 1,
        };
        let bloom_glow = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viewport_bloom_glow"),
            size: bloom_extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: BLOOM_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let bloom_glow_view = bloom_glow.create_view(&wgpu::TextureViewDescriptor::default());

        let bloom_a = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viewport_bloom_a"),
            size: bloom_extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: BLOOM_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let bloom_a_view = bloom_a.create_view(&wgpu::TextureViewDescriptor::default());

        let bloom_b = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viewport_bloom_b"),
            size: bloom_extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: BLOOM_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let bloom_b_view = bloom_b.create_view(&wgpu::TextureViewDescriptor::default());

        let bloom_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("viewport_bloom_depth"),
            size: bloom_extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let bloom_depth_view = bloom_depth.create_view(&wgpu::TextureViewDescriptor::default());

        // wgpu requires copy_texture_to_buffer bytes_per_row aligned to COPY_BYTES_PER_ROW_ALIGNMENT (256).
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let unpadded = w * 4;
        let readback_bytes_per_row = unpadded.div_ceil(align) * align;
        let readback_size = (readback_bytes_per_row as u64) * (h as u64);
        let readback_slots = std::array::from_fn(|i| ReadbackSlot {
            buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if i == 0 {
                    "viewport_readback_staging_0"
                } else {
                    "viewport_readback_staging_1"
                }),
                size: readback_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            state: ReadbackState::Idle,
            frame_seq: 0,
        });

        Self {
            width: w,
            height: h,
            _msaa_color: msaa_color,
            msaa_color_view,
            resolve_color,
            resolve_color_view,
            _depth: depth,
            depth_view,
            _outline_mask: outline_mask,
            outline_mask_view,
            bloom_w,
            bloom_h,
            _bloom_glow: bloom_glow,
            bloom_glow_view,
            _bloom_a: bloom_a,
            bloom_a_view,
            _bloom_b: bloom_b,
            bloom_b_view,
            _bloom_depth: bloom_depth,
            bloom_depth_view,
            readback_slots,
            readback_bytes_per_row,
        }
    }

    pub fn copy_ready_slot_to_bgra(&mut self, slot_idx: usize, out_bgra: &mut [u8]) -> usize {
        let expected_bytes = (self.width as usize) * (self.height as usize) * 4;
        let slot = &mut self.readback_slots[slot_idx];
        debug_assert!(slot.is_ready());
        let slice = slot.buf.slice(..);
        let mapped = slice.get_mapped_range();
        let row_bytes = (self.width as usize) * 4;
        let padded_row = self.readback_bytes_per_row as usize;
        if row_bytes == padded_row {
            out_bgra[..expected_bytes].copy_from_slice(&mapped[..expected_bytes]);
        } else {
            for y in 0..(self.height as usize) {
                let src = &mapped[y * padded_row..y * padded_row + row_bytes];
                let dst = &mut out_bgra[y * row_bytes..(y + 1) * row_bytes];
                dst.copy_from_slice(src);
            }
        }
        drop(mapped);
        slot.buf.unmap();
        slot.state = ReadbackState::Idle;
        slot.frame_seq = 0;
        expected_bytes
    }
}
