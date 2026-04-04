use std::fmt;

#[derive(Debug)]
pub enum VideoError {
    GstreamerInit(glib::Error),
    PipelineState(gstreamer::StateChangeError),
    VulkanImport(String),
    NoGpuContext,
    NoDmaBuf,
}

impl fmt::Display for VideoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GstreamerInit(e) => write!(f, "GStreamer init failed: {e}"),
            Self::PipelineState(e) => write!(f, "pipeline state change failed: {e}"),
            Self::VulkanImport(msg) => write!(f, "Vulkan DMA-BUF import failed: {msg}"),
            Self::NoGpuContext => write!(f, "no GPU context available from window"),
            Self::NoDmaBuf => write!(f, "buffer does not contain DMA-BUF memory"),
        }
    }
}

impl std::error::Error for VideoError {}
