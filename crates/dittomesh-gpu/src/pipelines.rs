//! wgpu render pipeline and bind-group-layout definitions for all viewport passes.

use std::borrow::Cow;

use crate::bloom::BLOOM_SAMPLES;
use crate::resources::{BLOOM_FORMAT, COLOR_FORMAT, DEPTH_FORMAT, OUTLINE_MASK_FORMAT};
use crate::shaders::{BACKDROP_WGSL, BLOOM_WGSL, GRID_WGSL, MESH_WGSL, OUTLINE_WGSL, OVERLAY_WGSL, SHINE_WGSL};

const MOONSHINE_VERTEX_ATTRS: [wgpu::VertexAttribute; 4] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Snorm16x2,
        offset: 12,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Unorm8x4,
        offset: 20,
        shader_location: 2,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x2,
        offset: 24,
        shader_location: 3,
    },
];

const MOONSHINE_POS_UV_ATTRS: [wgpu::VertexAttribute; 2] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x2,
        offset: 24,
        shader_location: 3,
    },
];

const LINE_VERTEX_ATTRS: [wgpu::VertexAttribute; 2] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 12,
        shader_location: 1,
    },
];

const POINT_VERTEX_ATTRS: [wgpu::VertexAttribute; 4] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x2,
        offset: 12,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 20,
        shader_location: 2,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32,
        offset: 36,
        shader_location: 3,
    },
];

const SYM_VERTEX_ATTRS: [wgpu::VertexAttribute; 4] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 12,
        shader_location: 1,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x2,
        offset: 24,
        shader_location: 2,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x4,
        offset: 32,
        shader_location: 3,
    },
];

fn moonshine_vbuf_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: 48,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &MOONSHINE_VERTEX_ATTRS,
    }
}

fn moonshine_pos_uv_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: 48,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &MOONSHINE_POS_UV_ATTRS,
    }
}

fn line_vbuf_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: 28,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &LINE_VERTEX_ATTRS,
    }
}

fn point_vbuf_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: 40,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &POINT_VERTEX_ATTRS,
    }
}

fn sym_vbuf_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: 48,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &SYM_VERTEX_ATTRS,
    }
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages, min_size: Option<u64>) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: min_size.and_then(std::num::NonZeroU64::new),
        },
        count: None,
    }
}

fn sampler_entry_stages(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    sampler_entry_stages(binding, wgpu::ShaderStages::FRAGMENT)
}

fn tex2d_entry_stages(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn tex2d_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    tex2d_entry_stages(binding, wgpu::ShaderStages::FRAGMENT)
}

fn alpha_blend() -> wgpu::BlendState {
    wgpu::BlendState::ALPHA_BLENDING
}

/// The pipeline that draws both sides of a surface, and the one that leaves out the backs.
fn both_and_front(make: impl Fn(Option<wgpu::Face>) -> wgpu::RenderPipeline) -> [wgpu::RenderPipeline; 2] {
    [make(None), make(Some(wgpu::Face::Back))]
}

/// Those that come in pairs draw both sides of a surface, or leave out the backs.
pub struct GpuPipelines {
    pub backdrop_bgl: wgpu::BindGroupLayout,
    pub grid_bgl: wgpu::BindGroupLayout,
    pub overlay_bgl: wgpu::BindGroupLayout,
    pub mesh_bgl: wgpu::BindGroupLayout,
    pub tex_sample_bgl: wgpu::BindGroupLayout,
    pub bloom_blur_bgl: wgpu::BindGroupLayout,
    pub bloom_shine_bgl: wgpu::BindGroupLayout,

    pub backdrop: wgpu::RenderPipeline,
    pub mesh_opaque: [wgpu::RenderPipeline; 2],
    pub mesh_xray: wgpu::RenderPipeline,
    pub grid: wgpu::RenderPipeline,
    pub outline_mask: [wgpu::RenderPipeline; 2],
    pub outline_comp: wgpu::RenderPipeline,
    pub line_depth: wgpu::RenderPipeline,
    pub line_overlay: wgpu::RenderPipeline,
    pub tri_depth: wgpu::RenderPipeline,
    pub point_depth: wgpu::RenderPipeline,
    pub point_overlay: wgpu::RenderPipeline,
    pub sym_plane: wgpu::RenderPipeline,
    pub bloom_emissive: [wgpu::RenderPipeline; 2],
    pub bloom_blur: wgpu::RenderPipeline,
    pub bloom_halve: wgpu::RenderPipeline,
    /// Blurs too, and adds the next smaller size.
    pub bloom_sum: wgpu::RenderPipeline,
    pub bloom_shine: wgpu::RenderPipeline,
}

impl GpuPipelines {
    pub fn new(device: &wgpu::Device, sample_count: u32) -> Self {
        let backdrop_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_backdrop"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT, Some(32))],
        });
        let grid_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_grid"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT, Some(192))],
        });
        let overlay_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_overlay"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT, Some(96))],
        });
        let mesh_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_mesh"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT, Some(160)),
                sampler_entry_stages(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                tex2d_entry(2),
                tex2d_entry_stages(3, wgpu::ShaderStages::VERTEX_FRAGMENT),
                tex2d_entry(4),
                tex2d_entry(5),
                tex2d_entry(6),
            ],
        });
        let tex_sample_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_tex_sample"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT, None),
                sampler_entry(1),
                tex2d_entry(2),
            ],
        });
        let bloom_blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_bloom_blur"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT, None),
                sampler_entry(1),
                tex2d_entry(2),
                tex2d_entry(3),
            ],
        });

        let bloom_shine_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_bloom_shine"),
            entries: &[tex2d_entry(0), sampler_entry(1), tex2d_entry(2)],
        });

        let backdrop_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_backdrop"),
            bind_group_layouts: &[&backdrop_bgl],
            push_constant_ranges: &[],
        });
        let grid_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_grid"),
            bind_group_layouts: &[&grid_bgl],
            push_constant_ranges: &[],
        });
        let overlay_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_overlay"),
            bind_group_layouts: &[&overlay_bgl],
            push_constant_ranges: &[],
        });
        let mesh_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_mesh"),
            bind_group_layouts: &[&mesh_bgl],
            push_constant_ranges: &[],
        });
        let tex_sample_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_tex_sample"),
            bind_group_layouts: &[&tex_sample_bgl],
            push_constant_ranges: &[],
        });
        let bloom_blur_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_bloom_blur"),
            bind_group_layouts: &[&bloom_blur_bgl],
            push_constant_ranges: &[],
        });
        let bloom_shine_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_bloom_shine"),
            bind_group_layouts: &[&bloom_shine_bgl],
            push_constant_ranges: &[],
        });

        let backdrop_mod = create_wgsl(device, "backdrop", BACKDROP_WGSL);
        let mesh_mod = create_wgsl(device, "mesh", MESH_WGSL);
        let grid_mod = create_wgsl(device, "grid", GRID_WGSL);
        let outline_mod = create_wgsl(device, "outline", OUTLINE_WGSL);
        let overlay_mod = create_wgsl(device, "overlay", OVERLAY_WGSL);
        let bloom_mod = create_wgsl(device, "bloom", BLOOM_WGSL);
        let shine_mod = create_wgsl(device, "shine", SHINE_WGSL);

        let msaa = wgpu::MultisampleState {
            count: sample_count,
            mask: !0,
            alpha_to_coverage_enabled: false,
        };
        let single_sample = wgpu::MultisampleState::default();

        let backdrop = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pipe_backdrop"),
            layout: Some(&backdrop_layout),
            vertex: wgpu::VertexState {
                module: &backdrop_mod,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa,
            fragment: Some(wgpu::FragmentState {
                module: &backdrop_mod,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: COLOR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });

        let mesh_opaque = both_and_front(|cull_mode| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pipe_mesh_opaque"),
            layout: Some(&mesh_layout),
            vertex: wgpu::VertexState {
                module: &mesh_mod,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[moonshine_vbuf_layout()],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: msaa,
            fragment: Some(wgpu::FragmentState {
                module: &mesh_mod,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: COLOR_FORMAT,
                    blend: Some(alpha_blend()),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        }));

        let mesh_xray = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pipe_mesh_xray"),
            layout: Some(&mesh_layout),
            vertex: wgpu::VertexState {
                module: &mesh_mod,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[moonshine_vbuf_layout()],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa,
            fragment: Some(wgpu::FragmentState {
                module: &mesh_mod,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: COLOR_FORMAT,
                    blend: Some(alpha_blend()),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });

        let grid = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pipe_grid"),
            layout: Some(&grid_layout),
            vertex: wgpu::VertexState {
                module: &grid_mod,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa,
            fragment: Some(wgpu::FragmentState {
                module: &grid_mod,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: COLOR_FORMAT,
                    blend: Some(alpha_blend()),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });

        let outline_mask = both_and_front(|cull_mode| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pipe_outline_mask"),
            layout: Some(&mesh_layout),
            vertex: wgpu::VertexState {
                module: &mesh_mod,
                entry_point: Some("vs_outline_mask"),
                compilation_options: Default::default(),
                buffers: &[moonshine_vbuf_layout()],
            },
            primitive: wgpu::PrimitiveState { cull_mode, ..Default::default() },
            depth_stencil: None,
            multisample: single_sample,
            fragment: Some(wgpu::FragmentState {
                module: &mesh_mod,
                entry_point: Some("fs_outline_mask"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: OUTLINE_MASK_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::RED,
                })],
            }),
            multiview: None,
            cache: None,
        }));

        let outline_comp = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pipe_outline_comp"),
            layout: Some(&tex_sample_layout),
            vertex: wgpu::VertexState {
                module: &outline_mod,
                entry_point: Some("vs_comp"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa,
            fragment: Some(wgpu::FragmentState {
                module: &outline_mod,
                entry_point: Some("fs_comp"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: COLOR_FORMAT,
                    blend: Some(alpha_blend()),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });

        let line_depth = create_overlay_pipeline(
            device,
            "pipe_line_depth",
            &overlay_layout,
            &overlay_mod,
            "vs_line",
            "fs_line",
            line_vbuf_layout(),
            wgpu::PrimitiveTopology::LineList,
            wgpu::CompareFunction::LessEqual,
            msaa,
        );
        let line_overlay = create_overlay_pipeline(
            device,
            "pipe_line_overlay",
            &overlay_layout,
            &overlay_mod,
            "vs_line",
            "fs_line",
            line_vbuf_layout(),
            wgpu::PrimitiveTopology::LineList,
            wgpu::CompareFunction::Always,
            msaa,
        );
        let point_depth = create_overlay_pipeline(
            device,
            "pipe_point_depth",
            &overlay_layout,
            &overlay_mod,
            "vs_point",
            "fs_point",
            point_vbuf_layout(),
            wgpu::PrimitiveTopology::TriangleList,
            wgpu::CompareFunction::LessEqual,
            msaa,
        );
        let point_overlay = create_overlay_pipeline(
            device,
            "pipe_point_overlay",
            &overlay_layout,
            &overlay_mod,
            "vs_point",
            "fs_point",
            point_vbuf_layout(),
            wgpu::PrimitiveTopology::TriangleList,
            wgpu::CompareFunction::Always,
            msaa,
        );
        let sym_plane = create_overlay_pipeline(
            device,
            "pipe_sym_plane",
            &overlay_layout,
            &overlay_mod,
            "vs_sym",
            "fs_sym",
            sym_vbuf_layout(),
            wgpu::PrimitiveTopology::TriangleList,
            wgpu::CompareFunction::LessEqual,
            msaa,
        );
        let tri_depth = create_overlay_pipeline(
            device,
            "pipe_tri_depth",
            &overlay_layout,
            &overlay_mod,
            "vs_line",
            "fs_line",
            line_vbuf_layout(),
            wgpu::PrimitiveTopology::TriangleList,
            wgpu::CompareFunction::LessEqual,
            msaa,
        );

        let bloom_emissive = both_and_front(|cull_mode| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pipe_bloom_emissive"),
            layout: Some(&tex_sample_layout),
            vertex: wgpu::VertexState {
                module: &bloom_mod,
                entry_point: Some("vs_emissive"),
                compilation_options: Default::default(),
                buffers: &[moonshine_pos_uv_layout()],
            },
            primitive: wgpu::PrimitiveState { cull_mode, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: BLOOM_SAMPLES, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module: &bloom_mod,
                entry_point: Some("fs_emissive"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: BLOOM_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        }));

        let bloom_pass = |label: &str, entry_point: &str| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&bloom_blur_layout),
            vertex: wgpu::VertexState {
                module: &bloom_mod,
                entry_point: Some("vs_quad"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: single_sample,
            fragment: Some(wgpu::FragmentState {
                module: &bloom_mod,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: BLOOM_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });
        let bloom_halve = bloom_pass("pipe_bloom_halve", "fs_halve");
        let bloom_blur = bloom_pass("pipe_bloom_blur", "fs_blur");
        let bloom_sum = bloom_pass("pipe_bloom_sum", "fs_sum");

        let bloom_shine = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pipe_bloom_shine"),
            layout: Some(&bloom_shine_layout),
            vertex: wgpu::VertexState {
                module: &shine_mod,
                entry_point: Some("vs_cover"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa,
            fragment: Some(wgpu::FragmentState {
                module: &shine_mod,
                entry_point: Some("fs_shine"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: COLOR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });

        Self {
            backdrop_bgl,
            grid_bgl,
            overlay_bgl,
            mesh_bgl,
            tex_sample_bgl,
            bloom_blur_bgl,
            bloom_shine_bgl,
            backdrop,
            mesh_opaque,
            mesh_xray,
            grid,
            outline_mask,
            outline_comp,
            line_depth,
            line_overlay,
            tri_depth,
            point_depth,
            point_overlay,
            sym_plane,
            bloom_emissive,
            bloom_blur,
            bloom_halve,
            bloom_sum,
            bloom_shine,
        }
    }
}

fn create_wgsl(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    })
}

#[allow(clippy::too_many_arguments)]
fn create_overlay_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    vs_entry: &str,
    fs_entry: &str,
    vbuf: wgpu::VertexBufferLayout<'static>,
    topology: wgpu::PrimitiveTopology,
    depth_compare: wgpu::CompareFunction,
    multisample: wgpu::MultisampleState,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(vs_entry),
            compilation_options: Default::default(),
            buffers: &[vbuf],
        },
        primitive: wgpu::PrimitiveState {
            topology,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: false,
            depth_compare,
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample,
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs_entry),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: COLOR_FORMAT,
                blend: Some(alpha_blend()),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview: None,
        cache: None,
    })
}
