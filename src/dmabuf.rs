use std::os::fd::RawFd;

use gstreamer_allocators::DmaBufMemory;
use gstreamer_video::VideoMeta;

use crate::VideoError;

#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameColorimetry {
    pub range: gstreamer_video::VideoColorRange,
    pub matrix: gstreamer_video::VideoColorMatrix,
    pub transfer: gstreamer_video::VideoTransferFunction,
    pub primaries: gstreamer_video::VideoColorPrimaries,
}

fn colorimetry_from_sample(sample: &gstreamer::Sample) -> Option<FrameColorimetry> {
    let caps = sample.caps()?;
    let video_info = gstreamer_video::VideoInfo::from_caps(caps).ok()?;
    let c = video_info.colorimetry();
    Some(FrameColorimetry {
        range: c.range(),
        matrix: c.matrix(),
        transfer: c.transfer(),
        primaries: c.primaries(),
    })
}

pub(crate) struct DmaBufFrame {
    pub fds: Vec<RawFd>,
    pub offsets: Vec<u32>,
    pub strides: Vec<u32>,
    pub width: u32,
    pub height: u32,
    /// Per-plane allocation sizes from CUDA VMM (rounded to granularity).
    /// None for native DMA-BUF where Vulkan can query the size itself.
    pub alloc_sizes: Option<Vec<u64>>,
    pub colorimetry: Option<FrameColorimetry>,
    /// Keeps the GStreamer sample alive so the DMA-BUF fds remain valid.
    /// None for CUDA-exported DMA-BUFs (the fd owns the memory independently).
    pub _keepalive: Option<gstreamer::Sample>,
}

impl Drop for DmaBufFrame {
    fn drop(&mut self) {
        // CUDA-exported frames (_keepalive is None) own their fds — close them.
        // Native DMA-BUF frames borrow fds from GStreamer via _keepalive.
        if self._keepalive.is_none() {
            for &fd in &self.fds {
                unsafe { libc::close(fd) };
            }
        }
    }
}

/// A raw NV12 frame with CPU-accessible pixel data.
pub(crate) struct RawNv12Frame {
    pub y_data: Vec<u8>,
    pub uv_data: Vec<u8>,
    pub y_stride: u32,
    pub uv_stride: u32,
    pub width: u32,
    pub height: u32,
    pub colorimetry: Option<FrameColorimetry>,
}

/// Either a zero-copy DMA-BUF frame or a raw NV12 frame that needs upload.
pub(crate) enum VideoFrame {
    DmaBuf(DmaBufFrame),
    Raw(RawNv12Frame),
}

impl VideoFrame {
    pub fn colorimetry(&self) -> Option<FrameColorimetry> {
        match self {
            VideoFrame::DmaBuf(f) => f.colorimetry,
            VideoFrame::Raw(f) => f.colorimetry,
        }
    }
}

/// Extract a video frame from a GStreamer sample.
///
/// Priority:
/// 1. DMA-BUF (zero-copy, e.g. VA-API on AMD/Intel)
/// 2. CUDA → Vulkan export (zero-copy on NVIDIA with cuda feature)
/// 3. Raw NV12 buffer mapping (CPU upload fallback)
pub(crate) fn extract_frame(
    sample: gstreamer::Sample,
    #[cfg(feature = "cuda")] cuda_exporter: Option<&crate::cuda::CudaDmaBufExporter>,
) -> Result<VideoFrame, VideoError> {
    use std::sync::atomic::{AtomicU8, Ordering};
    // 0 = not logged, 1 = logged
    static LOGGED_PATH: AtomicU8 = AtomicU8::new(0);

    // 1. Try native DMA-BUF extraction (VA-API on AMD/Intel)
    match extract_dmabuf(&sample) {
        Ok(frame) => {
            if LOGGED_PATH.swap(1, Ordering::Relaxed) == 0 {
                log::info!(
                    "zero-copy DMA-BUF path active: {}x{}, {} fd(s)",
                    frame.width,
                    frame.height,
                    frame.fds.len()
                );
            }
            return Ok(VideoFrame::DmaBuf(frame));
        }
        Err(_) => {}
    }

    // 2. Try CUDA → DMA-BUF export (NVDEC on NVIDIA)
    #[cfg(feature = "cuda")]
    if let Some(exporter) = cuda_exporter {
        match crate::cuda::extract_cuda_frame(&sample) {
            None => {
                if LOGGED_PATH.load(Ordering::Relaxed) == 0 {
                    let caps_str = sample.caps().map(|c| c.to_string()).unwrap_or_default();
                    log::debug!(
                        "cuda: sample is not CUDAMemory (caps: {caps_str}), \
                         NVDEC may not be active for this stream"
                    );
                }
            }
            Some(info) => {
                match exporter.export_nv12(
                    info.dev_ptr,
                    info.width,
                    info.height,
                    info.y_stride,
                    info.uv_offset,
                    info.uv_stride,
                ) {
                    Ok(mut frame) => {
                        frame.colorimetry = colorimetry_from_sample(&sample);
                        if LOGGED_PATH.swap(1, Ordering::Relaxed) == 0 {
                            log::info!(
                                "CUDA → DMA-BUF zero-copy path active: {}x{}",
                                frame.width,
                                frame.height
                            );
                        }
                        return Ok(VideoFrame::DmaBuf(frame));
                    }
                    Err(e) => {
                        log::warn!("cuda: export failed: {e}, falling back to raw NV12");
                    }
                }
            }
        }
    }

    // 3. Fallback: raw NV12 buffer mapping (CPU upload)
    let frame = extract_raw_nv12(sample)?;
    if let VideoFrame::Raw(ref raw) = frame {
        if LOGGED_PATH.swap(1, Ordering::Relaxed) == 0 {
            log::info!(
                "raw NV12 upload path active: {}x{} (no DMA-BUF available)",
                raw.width,
                raw.height
            );
        }
    }
    Ok(frame)
}

fn extract_dmabuf(sample: &gstreamer::Sample) -> Result<DmaBufFrame, VideoError> {
    let buffer = sample.buffer().ok_or(VideoError::NoDmaBuf)?;
    let caps = sample.caps().ok_or(VideoError::NoDmaBuf)?;

    let video_info =
        gstreamer_video::VideoInfo::from_caps(caps).map_err(|_| VideoError::NoDmaBuf)?;
    let width = video_info.width();
    let height = video_info.height();
    let colorimetry = colorimetry_from_sample(sample);

    let n_memories = buffer.n_memory();
    if n_memories == 0 {
        return Err(VideoError::NoDmaBuf);
    }

    let mut fds = Vec::new();
    let mut offsets = Vec::new();
    let mut strides = Vec::new();

    // Try to get plane info from VideoMeta first
    if let Some(video_meta) = buffer.meta::<VideoMeta>() {
        for plane in 0..video_info.n_planes() {
            offsets.push(video_meta.offset()[plane as usize] as u32);
            strides.push(video_meta.stride()[plane as usize] as u32);
        }
    } else {
        // Fall back to VideoInfo offsets/strides
        for plane in 0..video_info.n_planes() {
            offsets.push(video_info.offset()[plane as usize] as u32);
            strides.push(video_info.stride()[plane as usize] as u32);
        }
    }

    // Extract DMA-BUF file descriptors from each memory object
    for i in 0..n_memories {
        let mem = buffer.peek_memory(i);
        if let Some(dmabuf_mem) = mem.downcast_memory_ref::<DmaBufMemory>() {
            fds.push(dmabuf_mem.fd());
        } else {
            return Err(VideoError::NoDmaBuf);
        }
    }

    Ok(DmaBufFrame {
        fds,
        offsets,
        strides,
        width,
        height,
        colorimetry,
        alloc_sizes: None,
        _keepalive: Some(sample.clone()),
    })
}

fn extract_raw_nv12(sample: gstreamer::Sample) -> Result<VideoFrame, VideoError> {
    let buffer = sample.buffer().ok_or(VideoError::NoDmaBuf)?;
    let caps = sample.caps().ok_or(VideoError::NoDmaBuf)?;

    let video_info =
        gstreamer_video::VideoInfo::from_caps(caps).map_err(|_| VideoError::NoDmaBuf)?;
    let width = video_info.width();
    let height = video_info.height();
    let colorimetry = colorimetry_from_sample(&sample);

    let map = buffer.map_readable().map_err(|_| VideoError::NoDmaBuf)?;
    let data = map.as_slice();

    let y_offset = video_info.offset()[0] as usize;
    let uv_offset = video_info.offset()[1] as usize;
    let y_stride = video_info.stride()[0] as u32;
    let uv_stride = video_info.stride()[1] as u32;

    // Copy Y plane (height rows of y_stride bytes each)
    let mut y_data = Vec::with_capacity((y_stride * height) as usize);
    for row in 0..height as usize {
        let start = y_offset + row * y_stride as usize;
        let end = start + y_stride as usize;
        if end > data.len() {
            return Err(VideoError::NoDmaBuf);
        }
        y_data.extend_from_slice(&data[start..end]);
    }

    // Copy UV plane (height/2 rows of uv_stride bytes each)
    let uv_height = height / 2;
    let mut uv_data = Vec::with_capacity((uv_stride * uv_height) as usize);
    for row in 0..uv_height as usize {
        let start = uv_offset + row * uv_stride as usize;
        let end = start + uv_stride as usize;
        if end > data.len() {
            return Err(VideoError::NoDmaBuf);
        }
        uv_data.extend_from_slice(&data[start..end]);
    }

    Ok(VideoFrame::Raw(RawNv12Frame {
        y_data,
        uv_data,
        y_stride,
        uv_stride,
        width,
        height,
        colorimetry,
    }))
}
