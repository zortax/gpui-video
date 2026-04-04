# gpui-video

Hardware-accelerated video playback for [GPUI](https://gpui.rs), using GStreamer for decoding and wgpu for rendering.

> **Linux only.** This library depends on a [patched GPUI fork](https://github.com/zortax/zed/tree/feature/wgpu-surface-element) that exposes a wgpu-backed `Surface` element, which is currently only available on the Linux (Wayland) renderer.

## How it works

GStreamer decodes video frames (hardware-accelerated where available) and the library imports them into wgpu textures for display via GPUI's `Surface` element. An NV12-to-RGBA compute shader runs on the GPU to convert the decoded YUV data.

**Decode paths** (selected automatically):

| GPU | Decoder | Transfer | Feature flag |
|-----|---------|----------|-------------|
| AMD / Intel | VA-API | DMA-BUF zero-copy | none |
| NVIDIA | VA-API | GPU texture upload | none |
| NVIDIA | NVDEC | CUDA VMM zero-copy | `cuda` |
| Any | Software | CPU upload | none |

## Dependencies

- GStreamer 1.20+ with `gstreamer-plugins-base`, `gstreamer-plugins-good`, and VA-API or NVDEC plugins
- Vulkan-capable GPU and driver

## Usage

```rust
use gpui_video::{VideoPlayer, VideoSource, init};

// Call once at startup, before creating any players.
init().expect("failed to initialize GStreamer");

// Inside a GPUI window context:
let player = cx.new(|cx| VideoPlayer::new(window, cx).unwrap());
player.update(cx, |p, cx| {
    p.load(VideoSource::File("/path/to/video.mp4".into()), window, cx);
});
```

`VideoPlayer` implements `Render` and can be used as a standalone view, or embed its video surface into another view via `player.video_element()`.

## Feature flags

- **`cuda`** -- Enables NVIDIA CUDA zero-copy path. Dynamically loads `libcuda.so.1` at runtime; falls back gracefully if unavailable. Uses CUDA VMM to export decoded frames and imports them into Vulkan via opaque fd.

## Building

```sh
# Default (VA-API + software fallback)
cargo build

# With CUDA zero-copy on NVIDIA
cargo build --features cuda
```

## Example

A minimal player is included:

```sh
cargo run --example player --features cuda -- /path/to/video.mp4
```

Controls: Space (play/pause), Left/Right (seek), M (mute), Q (quit).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.
