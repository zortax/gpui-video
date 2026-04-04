use std::num::NonZeroU64;
use std::sync::Arc;

use gstreamer_video::{
    VideoColorMatrix, VideoColorPrimaries, VideoColorRange, VideoTransferFunction,
};

use crate::dmabuf::FrameColorimetry;

// Transfer function IDs (must match WGSL constants)
const TF_SRGB: f32 = 0.0;
const TF_LINEAR: f32 = 1.0;
const TF_PQ: f32 = 2.0;
const TF_HLG: f32 = 3.0;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct ColorParams {
    /// YUV→RGB matrix row 0 (padded to vec4)
    pub yuv_to_rgb_0: [f32; 4],
    /// YUV→RGB matrix row 1
    pub yuv_to_rgb_1: [f32; 4],
    /// YUV→RGB matrix row 2
    pub yuv_to_rgb_2: [f32; 4],
    /// [y_offset, y_scale, uv_offset, uv_scale]
    pub range_params: [f32; 4],
    /// [transfer_fn_id, peak_luminance, 0, 0]
    pub transfer_params: [f32; 4],
    /// Gamut conversion matrix rows (e.g. BT.2020→BT.709, or identity)
    pub gamut_0: [f32; 4],
    pub gamut_1: [f32; 4],
    pub gamut_2: [f32; 4],
}

impl ColorParams {
    /// Compute color parameters from GStreamer colorimetry metadata.
    /// Falls back to sensible defaults for unknown values.
    pub fn from_colorimetry(c: &FrameColorimetry, width: u32) -> Self {
        let (kr, kb) = match c.matrix {
            VideoColorMatrix::Bt601 => (0.299, 0.114),
            VideoColorMatrix::Bt709 => (0.2126, 0.0722),
            VideoColorMatrix::Bt2020 => (0.2627, 0.0593),
            VideoColorMatrix::Smpte240m => (0.212, 0.087),
            _ => {
                // Unknown matrix: guess from resolution
                if width >= 1280 {
                    (0.2126, 0.0722)
                } else {
                    (0.299, 0.114)
                }
            }
        };

        let yuv_matrix = compute_yuv_to_rgb_matrix(kr, kb);

        let range_params = match c.range {
            VideoColorRange::Range0_255 => [0.0_f32, 1.0, 128.0 / 255.0, 1.0],
            _ => [16.0 / 255.0, 255.0 / 219.0, 128.0 / 255.0, 255.0 / 224.0],
        };

        let transfer_fn = match c.transfer {
            VideoTransferFunction::Gamma10 => TF_LINEAR,
            VideoTransferFunction::Smpte2084 => TF_PQ,
            VideoTransferFunction::AribStdB67 => TF_HLG,
            // BT.709, sRGB, Gamma22, Gamma28, BT.601, etc. → treat as sRGB
            _ => TF_SRGB,
        };

        let peak_luminance = match c.transfer {
            VideoTransferFunction::Smpte2084 => 100.0, // PQ: 10000 nits max, map to SDR ~100 nits
            VideoTransferFunction::AribStdB67 => 10.0, // HLG: lower peak
            _ => 1.0,
        };

        let gamut = match c.primaries {
            VideoColorPrimaries::Bt2020 => BT2020_TO_BT709,
            _ => IDENTITY_3X3,
        };

        Self {
            yuv_to_rgb_0: [yuv_matrix[0][0], yuv_matrix[0][1], yuv_matrix[0][2], 0.0],
            yuv_to_rgb_1: [yuv_matrix[1][0], yuv_matrix[1][1], yuv_matrix[1][2], 0.0],
            yuv_to_rgb_2: [yuv_matrix[2][0], yuv_matrix[2][1], yuv_matrix[2][2], 0.0],
            range_params,
            transfer_params: [transfer_fn, peak_luminance, 0.0, 0.0],
            gamut_0: [gamut[0][0], gamut[0][1], gamut[0][2], 0.0],
            gamut_1: [gamut[1][0], gamut[1][1], gamut[1][2], 0.0],
            gamut_2: [gamut[2][0], gamut[2][1], gamut[2][2], 0.0],
        }
    }

    /// Default for BT.709 limited range (most common HD content).
    pub fn bt709_limited() -> Self {
        let yuv_matrix = compute_yuv_to_rgb_matrix(0.2126, 0.0722);
        Self {
            yuv_to_rgb_0: [yuv_matrix[0][0], yuv_matrix[0][1], yuv_matrix[0][2], 0.0],
            yuv_to_rgb_1: [yuv_matrix[1][0], yuv_matrix[1][1], yuv_matrix[1][2], 0.0],
            yuv_to_rgb_2: [yuv_matrix[2][0], yuv_matrix[2][1], yuv_matrix[2][2], 0.0],
            range_params: [16.0 / 255.0, 255.0 / 219.0, 128.0 / 255.0, 255.0 / 224.0],
            transfer_params: [TF_SRGB, 1.0, 0.0, 0.0],
            gamut_0: [1.0, 0.0, 0.0, 0.0],
            gamut_1: [0.0, 1.0, 0.0, 0.0],
            gamut_2: [0.0, 0.0, 1.0, 0.0],
        }
    }
}

/// Compute the 3x3 YUV→RGB matrix from Kr, Kb luma coefficients.
/// Input Y is already range-scaled, Cb/Cr are zero-centered and range-scaled.
fn compute_yuv_to_rgb_matrix(kr: f32, kb: f32) -> [[f32; 3]; 3] {
    let kg = 1.0 - kr - kb;
    [
        // R = Y + 2*(1-Kr)*Cr
        [1.0, 0.0, 2.0 * (1.0 - kr)],
        // G = Y - 2*Kb*(1-Kb)/Kg * Cb - 2*Kr*(1-Kr)/Kg * Cr
        [
            1.0,
            -2.0 * kb * (1.0 - kb) / kg,
            -2.0 * kr * (1.0 - kr) / kg,
        ],
        // B = Y + 2*(1-Kb)*Cb
        [1.0, 2.0 * (1.0 - kb), 0.0],
    ]
}

const IDENTITY_3X3: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// BT.2020 to BT.709 color gamut conversion matrix.
/// Derived from the chromaticity coordinates of both standards.
const BT2020_TO_BT709: [[f32; 3]; 3] = [
    [1.6605, -0.5876, -0.0728],
    [-0.1246, 1.1329, -0.0083],
    [-0.0182, -0.1006, 1.1187],
];

pub(crate) struct Nv12Pipeline {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    color_buffer: wgpu::Buffer,
}

impl Nv12Pipeline {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("nv12_to_rgba"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/nv12_to_rgba.wgsl").into()),
        });

        let bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("nv12_bind_group_layout"),
                entries: &[
                    // Y texture (R8Unorm)
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    // UV texture (RG8Unorm)
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    // Output RGBA texture (storage)
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba8Unorm,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    // Color params uniform buffer
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<ColorParams>() as u64
                            ),
                        },
                        count: None,
                    },
                ],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("nv12_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            ..Default::default()
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("nv12_to_rgba"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let color_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("color_params"),
            size: std::mem::size_of::<ColorParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            pipeline,
            bind_group_layout,
            color_buffer,
        }
    }

    pub fn dispatch(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        y_texture: &wgpu::Texture,
        uv_texture: &wgpu::Texture,
        output_texture: &wgpu::Texture,
        width: u32,
        height: u32,
        color_params: &ColorParams,
    ) {
        queue.write_buffer(&self.color_buffer, 0, bytemuck::bytes_of(color_params));

        let y_view = y_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let uv_view = uv_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let output_view = output_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nv12_bind_group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&y_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&uv_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&output_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.color_buffer.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("nv12_to_rgba_encoder"),
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nv12_to_rgba_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }

        queue.submit(std::iter::once(encoder.finish()));
    }
}

pub(crate) fn create_output_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> Arc<wgpu::Texture> {
    Arc::new(device.create_texture(&wgpu::TextureDescriptor {
        label: Some("video_output_rgba"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    }))
}
