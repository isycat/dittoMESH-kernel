//! Animated Mesh Point-Cache Engine (`point_cache.rs`) — Blender `.mdd` & `.pc2` Interchange!
//!
//! Zero-dependency animated vertex-cache recording, playback (with smooth fractional-frame
//! interpolation), and binary interchange for cloth, soft-body, fluid, and rigged animations:
//! - **LightWave / Blender `.mdd`** (Motion Designer Data, big-endian IEEE 754) Export & Import.
//! - **3ds Max / Blender `.pc2`** (Point Cache 2, little-endian IEEE 754) Export & Import.

use crate::scene::Mesh;

/// Multi-frame animated vertex position cache (`frames[f]` has `vertex_count * 3` floats `[x, y, z, ...]`).
#[derive(Debug, Clone, Default)]
pub struct MeshPointCache {
    pub vertex_count: usize,
    pub fps: f32,
    pub timestamps: Vec<f32>,
    pub frames: Vec<Vec<[f32; 3]>>,
}

impl MeshPointCache {
    pub fn new(vertex_count: usize, fps: f32) -> Self {
        Self {
            vertex_count,
            fps: fps.max(1.0),
            timestamps: Vec::new(),
            frames: Vec::new(),
        }
    }

    /// Captures the current deformed vertex positions of `mesh` at `time_sec`.
    pub fn record_frame(&mut self, mesh: &Mesh, time_sec: f32) -> bool {
        let vc = mesh.geom.vertex_count();
        if self.vertex_count == 0 {
            self.vertex_count = vc;
        }
        if vc != self.vertex_count || !time_sec.is_finite() {
            return false;
        }
        let mut pts = vec![[0.0f32; 3]; vc];
        if vc >= 16_384 {
            let dst_p = pts.as_mut_ptr() as usize;
            let px = &mesh.geom.px;
            let py = &mesh.geom.py;
            let pz = &mesh.geom.pz;
            crate::pool::parallel_for(vc, 4096, |beg, end| unsafe {
                let dp = dst_p as *mut [f32; 3];
                for i in beg..end {
                    *dp.add(i) = [px[i], py[i], pz[i]];
                }
            });
        } else {
            for i in 0..vc {
                pts[i] = [mesh.geom.px[i], mesh.geom.py[i], mesh.geom.pz[i]];
            }
        }
        self.timestamps.push(time_sec);
        self.frames.push(pts);
        true
    }

    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// Applies linearly interpolated cached vertex positions at `time_sec` directly onto `mesh`!
    pub fn apply_at_time(&self, mesh: &mut Mesh, time_sec: f32) -> bool {
        let nf = self.frames.len();
        if nf == 0 || mesh.geom.vertex_count() != self.vertex_count || !time_sec.is_finite() {
            return false;
        }
        let (fa, fb, alpha) = if nf == 1 || time_sec <= self.timestamps[0] {
            (0, 0, 0.0f32)
        } else if time_sec >= self.timestamps[nf - 1] {
            (nf - 1, nf - 1, 0.0f32)
        } else {
            let idx = self.timestamps.partition_point(|&t| t <= time_sec).saturating_sub(1).min(nf - 2);
            let span = (self.timestamps[idx + 1] - self.timestamps[idx]).max(1e-6);
            let a = ((time_sec - self.timestamps[idx]) / span).clamp(0.0, 1.0);
            (idx, idx + 1, a)
        };
        let pa = &self.frames[fa];
        let pb = &self.frames[fb];
        if self.vertex_count >= 16_384 {
            let px_p = mesh.geom.px.as_mut_ptr() as usize;
            let py_p = mesh.geom.py.as_mut_ptr() as usize;
            let pz_p = mesh.geom.pz.as_mut_ptr() as usize;
            crate::pool::parallel_for(self.vertex_count, 4096, |beg, end| unsafe {
                let px = px_p as *mut f32;
                let py = py_p as *mut f32;
                let pz = pz_p as *mut f32;
                for i in beg..end {
                    let a = pa[i];
                    let b = pb[i];
                    *px.add(i) = a[0] + (b[0] - a[0]) * alpha;
                    *py.add(i) = a[1] + (b[1] - a[1]) * alpha;
                    *pz.add(i) = a[2] + (b[2] - a[2]) * alpha;
                }
            });
        } else {
            for i in 0..self.vertex_count {
                mesh.geom.px[i] = pa[i][0] + (pb[i][0] - pa[i][0]) * alpha;
                mesh.geom.py[i] = pa[i][1] + (pb[i][1] - pa[i][1]) * alpha;
                mesh.geom.pz[i] = pa[i][2] + (pb[i][2] - pa[i][2]) * alpha;
            }
        }
        mesh.geom.recompute_normals_full();
        mesh.geom.recompute_aabb();
        mesh.pbvh.invalidate();
        mesh.ray_bvh.invalidate();
        mesh.dirty.mark_all_dirty(self.vertex_count as u32);
        true
    }

    /// Exports this cache in standard **LightWave / Blender `.mdd`** binary format (big-endian)!
    pub fn export_mdd(&self) -> Vec<u8> {
        let nf = self.frames.len();
        let np = self.vertex_count;
        let header_len = 8 + nf * 4;
        let frame_bytes = np * 12;
        let mut out = vec![0u8; header_len + nf * frame_bytes];
        out[0..4].copy_from_slice(&(nf as i32).to_be_bytes());
        out[4..8].copy_from_slice(&(np as i32).to_be_bytes());
        for (i, &t) in self.timestamps.iter().enumerate() {
            let off = 8 + i * 4;
            out[off..off + 4].copy_from_slice(&t.to_be_bytes());
        }
        if nf * np >= 16_384 && nf > 0 {
            let out_p = out.as_mut_ptr() as usize;
            let frames = &self.frames;
            crate::pool::parallel_for(nf, 1, |f_beg, f_end| unsafe {
                let dst = out_p as *mut u8;
                for f in f_beg..f_end {
                    let base = header_len + f * frame_bytes;
                    let fr = &frames[f];
                    for (vi, p) in fr.iter().enumerate() {
                        let off = base + vi * 12;
                        std::ptr::copy_nonoverlapping(p[0].to_be_bytes().as_ptr(), dst.add(off), 4);
                        std::ptr::copy_nonoverlapping(p[1].to_be_bytes().as_ptr(), dst.add(off + 4), 4);
                        std::ptr::copy_nonoverlapping(p[2].to_be_bytes().as_ptr(), dst.add(off + 8), 4);
                    }
                }
            });
        } else {
            let mut off = header_len;
            for fr in &self.frames {
                for p in fr {
                    out[off..off + 4].copy_from_slice(&p[0].to_be_bytes());
                    out[off + 4..off + 8].copy_from_slice(&p[1].to_be_bytes());
                    out[off + 8..off + 12].copy_from_slice(&p[2].to_be_bytes());
                    off += 12;
                }
            }
        }
        out
    }

    /// Imports a standard **LightWave / Blender `.mdd`** binary file with full bounds & overflow validation!
    pub fn import_mdd(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 {
            return Err("truncated MDD header".into());
        }
        let nf_i = i32::from_be_bytes(bytes[0..4].try_into().unwrap());
        let np_i = i32::from_be_bytes(bytes[4..8].try_into().unwrap());
        if nf_i <= 0 || np_i <= 0 || nf_i > 100_000 || np_i > 20_000_000 {
            return Err("invalid MDD frame or point count".into());
        }
        let (nf, np) = (nf_i as usize, np_i as usize);
        let ts_bytes = nf.checked_mul(4).ok_or("MDD timestamp overflow")?;
        let fr_bytes = nf.checked_mul(np).and_then(|v| v.checked_mul(12)).ok_or("MDD payload overflow")?;
        let req = 8usize.checked_add(ts_bytes).and_then(|v| v.checked_add(fr_bytes)).ok_or("MDD size overflow")?;
        if req > bytes.len() {
            return Err("truncated MDD payload".into());
        }
        let mut pos = 8usize;
        let mut timestamps = Vec::with_capacity(nf);
        for _ in 0..nf {
            timestamps.push(f32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()));
            pos += 4;
        }
        let data_start = pos;
        let frame_bytes = np * 12;
        let frames: Vec<Vec<[f32; 3]>> = if nf * np >= 16_384 {
            crate::pool::map_parts(nf, 1, |f_range| {
                let mut part = Vec::with_capacity(f_range.len());
                for f in f_range {
                    let mut fr = Vec::with_capacity(np);
                    let mut off = data_start + f * frame_bytes;
                    for _ in 0..np {
                        let x = f32::from_be_bytes(bytes[off..off + 4].try_into().unwrap());
                        let y = f32::from_be_bytes(bytes[off + 4..off + 8].try_into().unwrap());
                        let z = f32::from_be_bytes(bytes[off + 8..off + 12].try_into().unwrap());
                        fr.push([x, y, z]);
                        off += 12;
                    }
                    part.push(fr);
                }
                part
            })
        } else {
            let mut frames = Vec::with_capacity(nf);
            for _ in 0..nf {
                let mut fr = Vec::with_capacity(np);
                for _ in 0..np {
                    let x = f32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap());
                    let y = f32::from_be_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
                    let z = f32::from_be_bytes(bytes[pos + 8..pos + 12].try_into().unwrap());
                    fr.push([x, y, z]);
                    pos += 12;
                }
                frames.push(fr);
            }
            frames
        };
        let fps = if nf >= 2 && timestamps[1] > timestamps[0] {
            1.0 / (timestamps[1] - timestamps[0])
        } else {
            24.0
        };
        Ok(Self { vertex_count: np, fps, timestamps, frames })
    }

    /// Exports this cache in standard **3ds Max / Blender `.pc2` (Point Cache 2)** binary format!
    pub fn export_pc2(&self) -> Vec<u8> {
        let nf = self.frames.len();
        let np = self.vertex_count;
        let mut out = Vec::with_capacity(32 + nf * np * 12);
        out.extend_from_slice(b"POINTCACHE2\0"); // 12 bytes
        out.extend_from_slice(&1i32.to_le_bytes()); // fileVersion = 1
        out.extend_from_slice(&(np as i32).to_le_bytes());
        let start_frame = self.timestamps.first().copied().unwrap_or(0.0) * self.fps;
        out.extend_from_slice(&start_frame.to_le_bytes());
        out.extend_from_slice(&1.0f32.to_le_bytes()); // sampleRate = 1 frame/sample
        out.extend_from_slice(&(nf as i32).to_le_bytes());
        for fr in &self.frames {
            #[cfg(target_endian = "little")]
            {
                let bytes = unsafe {
                    std::slice::from_raw_parts(fr.as_ptr().cast::<u8>(), fr.len() * std::mem::size_of::<[f32; 3]>())
                };
                out.extend_from_slice(bytes);
            }
            #[cfg(not(target_endian = "little"))]
            for p in fr {
                out.extend_from_slice(&p[0].to_le_bytes());
                out.extend_from_slice(&p[1].to_le_bytes());
                out.extend_from_slice(&p[2].to_le_bytes());
            }
        }
        out
    }

    /// Imports a standard **3ds Max / Blender `.pc2` (Point Cache 2)** binary file!
    pub fn import_pc2(bytes: &[u8], fps: f32) -> Result<Self, String> {
        if bytes.len() < 32 || &bytes[0..12] != b"POINTCACHE2\0" {
            return Err("invalid PC2 header".into());
        }
        let np_i = i32::from_le_bytes(bytes[16..20].try_into().unwrap());
        let start_frame = f32::from_le_bytes(bytes[20..24].try_into().unwrap());
        let sample_rate = f32::from_le_bytes(bytes[24..28].try_into().unwrap()).max(1e-4);
        let nf_i = i32::from_le_bytes(bytes[28..32].try_into().unwrap());
        if nf_i <= 0 || np_i <= 0 || nf_i > 100_000 || np_i > 20_000_000 {
            return Err("invalid PC2 frame or point count".into());
        }
        let (nf, np) = (nf_i as usize, np_i as usize);
        let req = 32usize
            .checked_add(nf.checked_mul(np).and_then(|v| v.checked_mul(12)).ok_or("PC2 payload overflow")?)
            .ok_or("PC2 size overflow")?;
        if req > bytes.len() {
            return Err("truncated PC2 payload".into());
        }
        let eff_fps = fps.max(1.0);
        let mut pos = 32usize;
        let mut timestamps = Vec::with_capacity(nf);
        let mut frames = Vec::with_capacity(nf);
        for f in 0..nf {
            timestamps.push((start_frame + f as f32 * sample_rate) / eff_fps);
            let mut fr: Vec<[f32; 3]> = Vec::with_capacity(np);
            #[cfg(target_endian = "little")]
            {
                let byte_len = np * std::mem::size_of::<[f32; 3]>();
                // SAFETY: `pos + byte_len <= bytes.len()` verified above; `[f32; 3]` is plain little-endian data.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr().add(pos), fr.as_mut_ptr().cast::<u8>(), byte_len);
                    fr.set_len(np);
                }
                pos += byte_len;
            }
            #[cfg(not(target_endian = "little"))]
            for _ in 0..np {
                let x = f32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
                let y = f32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
                let z = f32::from_le_bytes(bytes[pos + 8..pos + 12].try_into().unwrap());
                fr.push([x, y, z]);
                pos += 12;
            }
            frames.push(fr);
        }
        Ok(Self { vertex_count: np, fps: eff_fps, timestamps, frames })
    }
}
