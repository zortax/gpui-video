mod converter;
#[cfg(feature = "cuda")]
pub(crate) mod cuda;
mod dmabuf;
mod error;
mod import;
mod pipeline;
mod player;
mod shader;
mod source;
mod state;

pub use error::VideoError;
pub use player::VideoPlayer;
pub use source::VideoSource;
pub use state::{AudioTrack, PlaybackState, SubtitleTrack, VideoEvent};
pub use url::Url;

/// Initialize GStreamer. Must be called before using any video functionality.
///
/// On NVIDIA GPUs, this enables VA-API HW decoding by default. When the `cuda`
/// feature is enabled, NVDEC decoders are boosted to be preferred, giving
/// CUDA-based HW decode with zero-copy export/import for rendering.
pub fn init() -> Result<(), VideoError> {
    // Enable NVIDIA VA-API driver (blocked by default in GStreamer's va plugin).
    // This gives HW decode via VA-API on NVIDIA GPUs.
    // SAFETY: Called before gstreamer::init() and before any other threads are spawned.
    unsafe { std::env::set_var("GST_VA_ALL_DRIVERS", "1") };

    gstreamer::init().map_err(VideoError::GstreamerInit)?;

    #[cfg(feature = "cuda")]
    boost_nvdec_ranks();

    Ok(())
}

/// Boost NVDEC decoder ranks so they are preferred over VA-API and software decoders.
///
/// NVDEC decoders output `video/x-raw(memory:CUDAMemory)`. GStreamer's autoplugging
/// inserts `cudadownload` which converts CUDA memory to DMA-BUF (on NVIDIA driver 535+),
/// giving us zero-copy import into Vulkan/wgpu via our existing DMA-BUF path.
#[cfg(feature = "cuda")]
fn boost_nvdec_ranks() {
    use glib::translate::IntoGlib;
    use gstreamer::prelude::*;

    let nvdec_elements = [
        "nvh264dec",
        "nvh264sldec",
        "nvh265dec",
        "nvh265sldec",
        "nvvp8dec",
        "nvvp9dec",
        "nvav1dec",
    ];

    for name in &nvdec_elements {
        if let Some(factory) = gstreamer::ElementFactory::find(name) {
            let rank = gstreamer::Rank::PRIMARY.into_glib() + 512;
            factory.set_rank(rank.into());
            log::debug!("cuda: boosted {name} rank to {rank}");
        }
    }
}
