use std::any::Any;
use std::sync::Arc;
use std::time::Duration;

use gpui::{
    Context, DevicePixels, EventEmitter, IntoElement, Render, Size, Styled, SurfaceSource, Task,
    Window, div, surface,
};

use crate::VideoError;
use crate::converter::FrameConverter;
use crate::dmabuf::VideoFrame;
use crate::pipeline::VideoPipeline;
use crate::source::VideoSource;
use crate::state::{AudioTrack, PlaybackState, SubtitleTrack, VideoEvent};

pub struct VideoPlayer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipeline: Option<Arc<VideoPipeline>>,
    converter: Option<FrameConverter>,
    current_frame: Option<CurrentFrame>,
    playback_state: PlaybackState,
    volume: f64,
    muted: bool,
    playback_rate: f64,
    looping: bool,
    _frame_task: Option<Task<()>>,
}

struct CurrentFrame {
    texture: Arc<wgpu::Texture>,
    width: u32,
    height: u32,
}

impl VideoPlayer {
    pub fn new(window: &mut Window, _cx: &mut Context<Self>) -> Result<Self, VideoError> {
        let (device, queue) = extract_gpu_context(window)?;

        Ok(Self {
            device,
            queue,
            pipeline: None,
            converter: None,
            current_frame: None,
            playback_state: PlaybackState::Stopped,
            volume: 1.0,
            muted: false,
            playback_rate: 1.0,
            looping: false,
            _frame_task: None,
        })
    }

    pub fn load(&mut self, source: VideoSource, _window: &mut Window, cx: &mut Context<Self>) {
        log::debug!("loading source: {:?}", source);
        self.stop_inner();

        let uri = source.to_uri();

        let pipeline = match VideoPipeline::new(&uri) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                log::error!("pipeline creation failed: {e}");
                cx.emit(VideoEvent::Error(e));
                return;
            }
        };

        // Apply current settings to the new pipeline
        pipeline.set_volume(self.volume);
        pipeline.set_muted(self.muted);

        self.pipeline = Some(Arc::clone(&pipeline));
        self.converter =
            match FrameConverter::new(Arc::clone(&self.device), Arc::clone(&self.queue)) {
                Ok(c) => Some(c),
                Err(e) => {
                    log::error!("converter creation failed: {e}");
                    cx.emit(VideoEvent::Error(e));
                    return;
                }
            };
        self.playback_state = PlaybackState::Playing;
        cx.emit(VideoEvent::StateChanged(PlaybackState::Playing));

        self.start_frame_task(pipeline, cx);
    }

    pub fn play(&mut self, cx: &mut Context<Self>) {
        if let Some(ref pipeline) = self.pipeline {
            let _ = pipeline.play();
            self.playback_state = PlaybackState::Playing;
            cx.emit(VideoEvent::StateChanged(PlaybackState::Playing));
        }
    }

    pub fn pause(&mut self, cx: &mut Context<Self>) {
        if let Some(ref pipeline) = self.pipeline {
            let _ = pipeline.pause();
            self.playback_state = PlaybackState::Paused;
            cx.emit(VideoEvent::StateChanged(PlaybackState::Paused));
        }
    }

    pub fn toggle_playback(&mut self, cx: &mut Context<Self>) {
        match self.playback_state {
            PlaybackState::Playing => self.pause(cx),
            PlaybackState::Paused => self.play(cx),
            _ => {}
        }
    }

    pub fn stop(&mut self, cx: &mut Context<Self>) {
        self.stop_inner();
        cx.emit(VideoEvent::StateChanged(PlaybackState::Stopped));
    }

    pub fn seek(&mut self, position: Duration, cx: &mut Context<Self>) {
        let _ = cx;
        if let Some(ref pipeline) = self.pipeline {
            pipeline.seek(position);
        }
    }

    pub fn volume(&self) -> f64 {
        self.volume
    }

    pub fn set_volume(&mut self, volume: f64, cx: &mut Context<Self>) {
        self.volume = volume;
        if let Some(ref pipeline) = self.pipeline {
            pipeline.set_volume(volume);
        }
        cx.emit(VideoEvent::VolumeChanged {
            volume: self.volume,
            muted: self.muted,
        });
    }

    pub fn is_muted(&self) -> bool {
        self.muted
    }

    pub fn set_muted(&mut self, muted: bool, cx: &mut Context<Self>) {
        self.muted = muted;
        if let Some(ref pipeline) = self.pipeline {
            pipeline.set_muted(muted);
        }
        cx.emit(VideoEvent::VolumeChanged {
            volume: self.volume,
            muted: self.muted,
        });
    }

    pub fn toggle_mute(&mut self, cx: &mut Context<Self>) {
        self.set_muted(!self.muted, cx);
    }

    pub fn playback_rate(&self) -> f64 {
        self.playback_rate
    }

    pub fn set_playback_rate(&mut self, rate: f64, cx: &mut Context<Self>) {
        if rate <= 0.0 {
            return;
        }
        self.playback_rate = rate;
        if let Some(ref pipeline) = self.pipeline {
            pipeline.set_playback_rate(rate);
        }
        cx.emit(VideoEvent::PlaybackRateChanged(rate));
    }

    pub fn is_looping(&self) -> bool {
        self.looping
    }

    pub fn set_looping(&mut self, looping: bool, cx: &mut Context<Self>) {
        self.looping = looping;
        cx.emit(VideoEvent::LoopingChanged(looping));
    }

    pub fn resolution(&self) -> Option<(u32, u32)> {
        self.current_frame.as_ref().map(|f| (f.width, f.height))
    }

    pub fn has_video(&self) -> bool {
        self.pipeline.is_some()
    }

    pub fn state(&self) -> PlaybackState {
        self.playback_state
    }

    pub fn position(&self) -> Option<Duration> {
        self.pipeline.as_ref()?.position()
    }

    pub fn duration(&self) -> Option<Duration> {
        self.pipeline.as_ref()?.duration()
    }

    // --- Audio track API ---

    /// Returns all audio tracks in the current media.
    pub fn audio_tracks(&self) -> Vec<AudioTrack> {
        self.pipeline
            .as_ref()
            .map(|p| p.audio_tracks())
            .unwrap_or_default()
    }

    /// Returns the currently selected audio track index, or `None` if no media is loaded.
    pub fn current_audio_track(&self) -> Option<i32> {
        self.pipeline.as_ref().map(|p| p.current_audio_track())
    }

    /// Select an audio track by index. Use `-1` for automatic selection.
    pub fn set_audio_track(&mut self, index: i32, cx: &mut Context<Self>) {
        if let Some(ref pipeline) = self.pipeline {
            pipeline.set_current_audio_track(index);
            cx.emit(VideoEvent::AudioTrackChanged(index));
        }
    }

    // --- Subtitle track API ---

    /// Returns all subtitle tracks in the current media.
    pub fn subtitle_tracks(&self) -> Vec<SubtitleTrack> {
        self.pipeline
            .as_ref()
            .map(|p| p.subtitle_tracks())
            .unwrap_or_default()
    }

    /// Returns the currently selected subtitle track index, or `None` if subtitles are
    /// disabled or no media is loaded.
    pub fn current_subtitle_track(&self) -> Option<i32> {
        self.pipeline.as_ref().and_then(|p| {
            if p.subtitles_enabled() {
                Some(p.current_subtitle_track())
            } else {
                None
            }
        })
    }

    /// Select a subtitle track by index, or `None` to disable subtitles.
    pub fn set_subtitle_track(&mut self, index: Option<i32>, cx: &mut Context<Self>) {
        if let Some(ref pipeline) = self.pipeline {
            match index {
                Some(i) => pipeline.set_current_subtitle_track(i),
                None => pipeline.disable_subtitles(),
            }
            cx.emit(VideoEvent::SubtitleTrackChanged(index));
        }
    }

    pub fn video_element(&self) -> impl IntoElement {
        if let Some(frame) = &self.current_frame {
            let source = SurfaceSource::Texture {
                texture: Arc::clone(&frame.texture) as Arc<dyn Any + Send + Sync>,
                size: Size {
                    width: DevicePixels(frame.width as i32),
                    height: DevicePixels(frame.height as i32),
                },
            };
            surface(source).size_full().into_any_element()
        } else {
            div().size_full().into_any_element()
        }
    }

    fn stop_inner(&mut self) {
        self._frame_task = None;
        if let Some(ref pipeline) = self.pipeline {
            let _ = pipeline.stop();
        }
        self.pipeline = None;
        self.converter = None;
        self.current_frame = None;
        self.playback_state = PlaybackState::Stopped;
    }

    fn start_frame_task(&mut self, pipeline: Arc<VideoPipeline>, cx: &mut Context<Self>) {
        let (tx, rx) = flume::bounded::<FrameMessage>(4);

        // Create a CUDA exporter for the pull thread (if available).
        // The exporter handles CUDA VMM alloc → copy → export, which is the
        // heavy part. The lighter Vulkan import + compute shader stays on the
        // GPUI thread where wgpu resource cleanup happens naturally.
        #[cfg(feature = "cuda")]
        let cuda_exporter = match crate::cuda::CudaDmaBufExporter::new() {
            Ok(e) => Some(e),
            Err(e) => {
                log::warn!("cuda: exporter unavailable: {e}");
                None
            }
        };

        std::thread::Builder::new()
            .name("gpui-video-pull".into())
            .spawn(move || {
                if let Err(e) = pipeline.play() {
                    log::error!("pipeline play failed: {e}");
                    let _ = tx.send(FrameMessage::Eos);
                    return;
                }
                loop {
                    match pipeline.pull_sample(Duration::from_millis(100)) {
                        Some(sample) => {
                            let frame = match crate::dmabuf::extract_frame(
                                sample,
                                #[cfg(feature = "cuda")]
                                cuda_exporter.as_ref(),
                            ) {
                                Ok(f) => f,
                                Err(e) => {
                                    log::warn!("frame extraction failed: {e}");
                                    continue;
                                }
                            };

                            if tx.send(FrameMessage::Frame(frame)).is_err() {
                                break;
                            }
                        }
                        None => {
                            if pipeline.is_eos() {
                                let _ = tx.send(FrameMessage::Eos);
                                break;
                            }
                        }
                    }
                }
            })
            .expect("failed to spawn frame pull thread");

        let task = cx.spawn(async move |this, cx| {
            loop {
                let msg = rx.recv_async().await;
                let result = this.update(cx, |player, cx| match msg {
                    Ok(FrameMessage::Frame(frame)) => {
                        let converter = match player.converter.as_mut() {
                            Some(c) => c,
                            None => return FrameAction::Stop,
                        };

                        match converter.convert(frame) {
                            Ok(texture) => {
                                let size = texture.size();
                                player.current_frame = Some(CurrentFrame {
                                    texture,
                                    width: size.width,
                                    height: size.height,
                                });
                                cx.notify();
                            }
                            Err(e) => {
                                log::error!("frame conversion error: {e}");
                            }
                        }
                        FrameAction::Continue
                    }
                    Ok(FrameMessage::Eos) => {
                        if player.looping {
                            if let Some(ref pipeline) = player.pipeline {
                                pipeline.seek(Duration::ZERO);
                                return FrameAction::Loop(Arc::clone(pipeline));
                            }
                        }
                        player.playback_state = PlaybackState::Stopped;
                        cx.emit(VideoEvent::EndOfStream);
                        FrameAction::Stop
                    }
                    Err(_) => FrameAction::Stop,
                });

                match result {
                    Ok(FrameAction::Continue) => continue,
                    Ok(FrameAction::Loop(pipeline)) => {
                        // Restart the frame task for looping
                        let _ = this.update(cx, |player, cx| {
                            player.start_frame_task(pipeline, cx);
                        });
                        break;
                    }
                    Ok(FrameAction::Stop) | Err(_) => break,
                }
            }
        });

        self._frame_task = Some(task);
    }
}

enum FrameMessage {
    Frame(VideoFrame),
    Eos,
}

enum FrameAction {
    Continue,
    Stop,
    Loop(Arc<VideoPipeline>),
}

impl EventEmitter<VideoEvent> for VideoPlayer {}

impl Render for VideoPlayer {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        self.video_element()
    }
}

fn extract_gpu_context(
    window: &mut Window,
) -> Result<(Arc<wgpu::Device>, Arc<wgpu::Queue>), VideoError> {
    let gpu_ctx = window.gpu_context().ok_or(VideoError::NoGpuContext)?;

    let (device, queue) = *gpu_ctx
        .downcast::<(Arc<wgpu::Device>, Arc<wgpu::Queue>)>()
        .map_err(|_| VideoError::NoGpuContext)?;

    Ok((device, queue))
}
