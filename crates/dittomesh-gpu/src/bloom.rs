//! The light that a lens spreads around what glows, in six sizes. Unreal's standard bloom, which game engines show
//! ditto3D's exports with, has the same sizes, widths and tints. ditto3D-renderer draws the same.

use crate::pipelines::GpuPipelines;
use crate::resources::{BLOOM_FORMAT, BlurUniforms, COLOR_FORMAT, DEPTH_FORMAT};

const SIZES: usize = 6;

/// With one sample, a line thinner than two pixels would lie between them and lose its glow here and there.
pub const BLOOM_SAMPLES: u32 = 4;

/// How much of the light is spread. Weaker, a glow looks like paint, because the screen can't show how bright it is.
const STRENGTH: f32 = 2.0;

/// How wide each size spreads light, as a share of the picture's width.
const WIDTHS: [f32; SIZES] = [0.012, 0.04, 0.08, 0.4, 1.2, 2.56];
const TINTS: [f32; SIZES] = [0.3465, 0.138, 0.1176, 0.066, 0.066, 0.061];
const MOST_TEXELS: f32 = 31.0;

/// The uniforms of a bell curve that ends `radius` texels from its middle. Each tap lies between two texels and so reads
/// both at once.
fn blur_uniforms(step: [f32; 2], radius: f32, strength: f32, adds_smaller: bool) -> BlurUniforms {
    let reach = radius.min(MOST_TEXELS);
    let count = reach as usize;
    let weight = |texel: usize| {
        let away = texel as f32 / reach.max(1.0);
        if texel <= count { (-16.7 * away * away).exp() } else { 0.0 }
    };
    let sum = weight(0) + 2.0 * (1..=count).map(weight).sum::<f32>();
    let pairs = count.div_ceil(2);
    let mut taps = [[0.0f32; 4]; 8];
    for pair in 0..pairs {
        let first = 2 * pair + 1;
        let (near, far) = (weight(first), weight(first + 1));
        let at = 2 * (pair % 2);
        taps[pair / 2][at] = first as f32 + far / (near + far);
        taps[pair / 2][at + 1] = (near + far) / sum;
    }
    BlurUniforms {
        step_smaller_taps: [step[0], step[1], if adds_smaller { 1.0 } else { 0.0 }, pairs as f32],
        strength_middle: [strength, weight(0) / sum, 0.0, 0.0],
        taps,
    }
}

struct Level {
    /// First the light itself. In the end that light blurred, and with it that of all smaller sizes.
    light: wgpu::TextureView,
    /// Blurred only from side to side, a step on the way.
    across: wgpu::TextureView,
    read_light: wgpu::BindGroup,
    /// Reads `across` and the next smaller size.
    read_across: wgpu::BindGroup,
}

/// What a glow is drawn through at one size of the picture. Made for the first frame in which something glows.
pub struct Bloom {
    levels: Vec<Level>,
    samples: wgpu::TextureView,
    depth: wgpu::TextureView,
    /// The picture without the glow and what lies over it.
    pub behind: wgpu::TextureView,
    pub shine_bg: wgpu::BindGroup,
}

impl Bloom {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipelines: &GpuPipelines,
        sampler: &wgpu::Sampler,
        width: u32,
        height: u32,
    ) -> Self {
        let target = |label: &str, width: u32, height: u32, format: wgpu::TextureFormat, sample_count: u32| {
            let sampled = if sample_count == 1 { wgpu::TextureUsages::TEXTURE_BINDING } else { wgpu::TextureUsages::empty() };
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | sampled,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let sizes: Vec<(u32, u32)> = (1..=SIZES).map(|i| ((width >> i).max(1), (height >> i).max(1))).collect();
        let views: Vec<_> = sizes
            .iter()
            .map(|&(w, h)| (target("bloom_light", w, h, BLOOM_FORMAT, 1), target("bloom_across", w, h, BLOOM_FORMAT, 1)))
            .collect();
        let bind = |uniforms: &BlurUniforms, light: &wgpu::TextureView, smaller: &wgpu::TextureView| {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ubo_bloom_blur"),
                size: std::mem::size_of::<BlurUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buffer, 0, bytemuck::bytes_of(uniforms));
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_bloom_blur"),
                layout: &pipelines.bloom_blur_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(light) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(smaller) },
                ],
            })
        };
        let reads: Vec<_> = (0..SIZES)
            .map(|i| {
                let (w, h) = (sizes[i].0 as f32, sizes[i].1 as f32);
                let (light, across) = &views[i];
                let radius = w * WIDTHS[i] / 2.0;
                let strength = STRENGTH * TINTS[i] / SIZES as f32;
                let smaller = views.get(i + 1).map(|(light, _)| light);
                (
                    bind(&blur_uniforms([1.0 / w, 0.0], radius, strength, false), light, light),
                    bind(&blur_uniforms([0.0, 1.0 / h], radius, strength, smaller.is_some()), across, smaller.unwrap_or(across)),
                )
            })
            .collect();
        let behind = target("bloom_behind", width, height, COLOR_FORMAT, 1);
        let shine_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_bloom_shine"),
            layout: &pipelines.bloom_shine_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&behind) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&views[0].0) },
            ],
        });
        Self {
            levels: views
                .into_iter()
                .zip(reads)
                .map(|((light, across), (read_light, read_across))| Level { light, across, read_light, read_across })
                .collect(),
            samples: target("bloom_samples", sizes[0].0, sizes[0].1, BLOOM_FORMAT, BLOOM_SAMPLES),
            depth: target("bloom_depth", sizes[0].0, sizes[0].1, DEPTH_FORMAT, BLOOM_SAMPLES),
            behind,
            shine_bg,
        }
    }

    /// Records the passes up to the light that `shine_bg` reads. `draw` draws what glows, and all that hides it.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, pipelines: &GpuPipelines, draw: impl FnOnce(&mut wgpu::RenderPass)) {
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pass_bloom_emissive"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.samples,
                    resolve_target: Some(&self.levels[0].light),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            draw(&mut pass);
        }
        let mut cover = |label: &str, into: &wgpu::TextureView, pipeline: &wgpu::RenderPipeline, read: &wgpu::BindGroup| {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: into,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, read, &[]);
            pass.draw(0..3, 0..1);
        };
        for pair in self.levels.windows(2) {
            cover("pass_bloom_halve", &pair[1].light, &pipelines.bloom_halve, &pair[0].read_light);
        }
        for level in self.levels.iter().rev() {
            cover("pass_bloom_blur_across", &level.across, &pipelines.bloom_blur, &level.read_light);
            cover("pass_bloom_blur_down", &level.light, &pipelines.bloom_sum, &level.read_across);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_weights_of_a_blur_add_up_to_one() {
        for radius in [0.0, 0.4, 1.0, 1.5, 5.76, 9.6, 24.0, 31.0, 200.0] {
            let blur = blur_uniforms([1.0, 0.0], radius, 1.0, false);
            let taps: f32 = blur.taps.iter().map(|two| two[1] + two[3]).sum();
            let sum = blur.strength_middle[1] + 2.0 * taps;
            assert!((sum - 1.0).abs() < 1e-5, "{sum} with a radius of {radius}");
        }
    }
}
