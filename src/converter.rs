use std::sync::Arc;

use crate::VideoError;
use crate::dmabuf::{FrameColorimetry, RawNv12Frame, VideoFrame};
use crate::import::DmaBufImporter;
use crate::shader::{self, ColorParams, Nv12Pipeline};

pub(crate) struct FrameConverter {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    importer: DmaBufImporter,
    nv12_pipeline: Nv12Pipeline,
    /// Double-buffered output textures to avoid GPU read/write hazards.
    /// While one texture is being read by the renderer, the other is written by the compute shader.
    output_textures: [Option<(Arc<wgpu::Texture>, u32, u32)>; 2],
    output_index: usize,
    cached_color_params: Option<(FrameColorimetry, ColorParams)>,
}

impl FrameConverter {
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Result<Self, VideoError> {
        let importer = DmaBufImporter::new(Arc::clone(&device))?;
        let nv12_pipeline = Nv12Pipeline::new(&device);

        Ok(Self {
            device,
            queue,
            importer,
            nv12_pipeline,
            output_textures: [None, None],
            output_index: 0,
            cached_color_params: None,
        })
    }

    pub fn convert(&mut self, frame: VideoFrame) -> Result<Arc<wgpu::Texture>, VideoError> {
        let colorimetry = frame.colorimetry();

        match frame {
            VideoFrame::DmaBuf(dmabuf_frame) => {
                let width = dmabuf_frame.width;
                let height = dmabuf_frame.height;
                let (y_texture, uv_texture) = self.importer.import(&dmabuf_frame)?;
                let color_params = self.resolve_color_params(colorimetry, width);
                self.convert_nv12(y_texture, uv_texture, width, height, &color_params)
            }
            VideoFrame::Raw(raw_frame) => {
                let colorimetry = raw_frame.colorimetry;
                self.convert_raw(raw_frame, colorimetry)
            }
        }
    }

    fn resolve_color_params(
        &mut self,
        colorimetry: Option<FrameColorimetry>,
        width: u32,
    ) -> ColorParams {
        if let Some(c) = colorimetry {
            // Check if we can reuse cached params (colorimetry unchanged)
            if let Some((cached_c, cached_params)) = &self.cached_color_params {
                if colorimetry_eq(cached_c, &c) {
                    return *cached_params;
                }
            }
            let params = ColorParams::from_colorimetry(&c, width);
            log::info!(
                "color params: matrix={:?}, range={:?}, transfer={:?}, primaries={:?}",
                c.matrix,
                c.range,
                c.transfer,
                c.primaries
            );
            self.cached_color_params = Some((c, params));
            params
        } else {
            ColorParams::bt709_limited()
        }
    }

    fn convert_raw(
        &mut self,
        frame: RawNv12Frame,
        colorimetry: Option<FrameColorimetry>,
    ) -> Result<Arc<wgpu::Texture>, VideoError> {
        let width = frame.width;
        let height = frame.height;

        // Create Y plane texture and upload data
        let y_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nv12_y_upload"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        self.queue.write_texture(
            y_texture.as_image_copy(),
            &frame.y_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(frame.y_stride),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        // Create UV plane texture and upload data
        let uv_width = width / 2;
        let uv_height = height / 2;

        let uv_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("nv12_uv_upload"),
            size: wgpu::Extent3d {
                width: uv_width,
                height: uv_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        self.queue.write_texture(
            uv_texture.as_image_copy(),
            &frame.uv_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(frame.uv_stride),
                rows_per_image: Some(uv_height),
            },
            wgpu::Extent3d {
                width: uv_width,
                height: uv_height,
                depth_or_array_layers: 1,
            },
        );

        let color_params = self.resolve_color_params(colorimetry, width);
        self.convert_nv12(y_texture, uv_texture, width, height, &color_params)
    }

    fn convert_nv12(
        &mut self,
        y_texture: wgpu::Texture,
        uv_texture: wgpu::Texture,
        width: u32,
        height: u32,
        color_params: &ColorParams,
    ) -> Result<Arc<wgpu::Texture>, VideoError> {
        // Alternate between two output textures to avoid writing to a texture
        // that the GPU may still be reading for the previous frame's render pass.
        let idx = self.output_index;
        self.output_index = 1 - idx;

        let output = match &self.output_textures[idx] {
            Some((tex, w, h)) if *w == width && *h == height => Arc::clone(tex),
            _ => {
                let tex = shader::create_output_texture(&self.device, width, height);
                self.output_textures[idx] = Some((Arc::clone(&tex), width, height));
                tex
            }
        };

        self.nv12_pipeline.dispatch(
            &self.device,
            &self.queue,
            &y_texture,
            &uv_texture,
            &output,
            width,
            height,
            color_params,
        );

        Ok(output)
    }
}

fn colorimetry_eq(a: &FrameColorimetry, b: &FrameColorimetry) -> bool {
    // Compare using Debug representation since GStreamer enums may not impl PartialEq
    format!("{:?}", a) == format!("{:?}", b)
}
