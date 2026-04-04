use std::time::Duration;

use gstreamer::prelude::*;
use gstreamer::tags;
use gstreamer_app::AppSink;
use gstreamer_video::VideoCapsBuilder;

use crate::VideoError;
use crate::state::{AudioTrack, SubtitleTrack};

pub(crate) struct VideoPipeline {
    pipeline: gstreamer::Element,
    appsink: AppSink,
}

impl VideoPipeline {
    pub fn new(uri: &str) -> Result<Self, VideoError> {
        let pipeline = gstreamer::ElementFactory::make("playbin")
            .property("uri", uri)
            .build()
            .map_err(|e| {
                VideoError::GstreamerInit(glib::Error::new(
                    gstreamer::CoreError::Failed,
                    &format!("failed to create playbin: {e}"),
                ))
            })?;

        let caps = Self::build_sink_caps();
        let appsink = AppSink::builder()
            .caps(&caps)
            .max_buffers(8)
            .drop(true)
            .build();

        pipeline.set_property("video-sink", &appsink);
        Ok(Self { pipeline, appsink })
    }

    fn build_sink_caps() -> gstreamer::Caps {
        // Accept DMA-BUF NV12 frames (zero-copy) or plain NV12 (upload fallback).
        // List DMA-BUF first so GStreamer prefers it when available.
        let dmabuf_caps = VideoCapsBuilder::new()
            .format(gstreamer_video::VideoFormat::Nv12)
            .features([gstreamer_allocators::CAPS_FEATURE_MEMORY_DMABUF])
            .build();

        let mut caps = dmabuf_caps;

        // When cuda is enabled, also accept CUDA memory caps.
        // We extract the CUDA device pointer and export via CUDA VMM ourselves.
        #[cfg(feature = "cuda")]
        {
            let cuda_caps = VideoCapsBuilder::new()
                .format(gstreamer_video::VideoFormat::Nv12)
                .features(["memory:CUDAMemory"])
                .build();
            caps.merge(cuda_caps);
        }

        let raw_caps = VideoCapsBuilder::new()
            .format(gstreamer_video::VideoFormat::Nv12)
            .build();
        caps.merge(raw_caps);

        caps
    }

    pub fn play(&self) -> Result<(), VideoError> {
        self.pipeline
            .set_state(gstreamer::State::Playing)
            .map_err(VideoError::PipelineState)?;
        Ok(())
    }

    pub fn pause(&self) -> Result<(), VideoError> {
        self.pipeline
            .set_state(gstreamer::State::Paused)
            .map_err(VideoError::PipelineState)?;
        Ok(())
    }

    pub fn stop(&self) -> Result<(), VideoError> {
        self.pipeline
            .set_state(gstreamer::State::Null)
            .map_err(VideoError::PipelineState)?;
        Ok(())
    }

    pub fn seek(&self, position: Duration) {
        let pos = gstreamer::ClockTime::from_nseconds(position.as_nanos() as u64);
        let _ = self.pipeline.seek_simple(gstreamer::SeekFlags::FLUSH, pos);
    }

    #[allow(dead_code)]
    pub fn volume(&self) -> f64 {
        self.pipeline.property::<f64>("volume")
    }

    pub fn set_volume(&self, volume: f64) {
        self.pipeline.set_property("volume", volume);
    }

    #[allow(dead_code)]
    pub fn is_muted(&self) -> bool {
        self.pipeline.property::<bool>("mute")
    }

    pub fn set_muted(&self, muted: bool) {
        self.pipeline.set_property("mute", muted);
    }

    pub fn set_playback_rate(&self, rate: f64) {
        let position = self
            .pipeline
            .query_position::<gstreamer::ClockTime>()
            .unwrap_or(gstreamer::ClockTime::ZERO);

        let _ = self.pipeline.seek(
            rate,
            gstreamer::SeekFlags::FLUSH | gstreamer::SeekFlags::ACCURATE,
            gstreamer::SeekType::Set,
            position,
            gstreamer::SeekType::End,
            gstreamer::ClockTime::ZERO,
        );
    }

    pub fn pull_sample(&self, timeout: Duration) -> Option<gstreamer::Sample> {
        let timeout = gstreamer::ClockTime::from_nseconds(timeout.as_nanos() as u64);
        self.appsink.try_pull_sample(timeout)
    }

    pub fn position(&self) -> Option<Duration> {
        self.pipeline
            .query_position::<gstreamer::ClockTime>()
            .map(|pos| Duration::from_nanos(pos.nseconds()))
    }

    pub fn duration(&self) -> Option<Duration> {
        self.pipeline
            .query_duration::<gstreamer::ClockTime>()
            .map(|dur| Duration::from_nanos(dur.nseconds()))
    }

    // --- Audio track API ---

    pub fn audio_track_count(&self) -> i32 {
        self.pipeline.property::<i32>("n-audio")
    }

    pub fn current_audio_track(&self) -> i32 {
        self.pipeline.property::<i32>("current-audio")
    }

    pub fn set_current_audio_track(&self, index: i32) {
        self.pipeline.set_property("current-audio", index);
    }

    pub fn audio_track(&self, index: i32) -> Option<AudioTrack> {
        if index < 0 || index >= self.audio_track_count() {
            return None;
        }
        let tag_list: Option<gstreamer::TagList> =
            self.pipeline.emit_by_name("get-audio-tags", &[&index]);
        let mut track = AudioTrack {
            index,
            language: None,
            language_name: None,
            codec: None,
            bitrate: None,
            channels: None,
            sample_rate: None,
        };
        if let Some(ref tl) = tag_list {
            track.language = tl.get::<tags::LanguageCode>().map(|t| t.get().to_string());
            track.language_name = tl.get::<tags::LanguageName>().map(|t| t.get().to_string());
            track.codec = tl.get::<tags::AudioCodec>().map(|t| t.get().to_string());
            track.bitrate = tl.get::<tags::Bitrate>().map(|t| t.get());
        }
        Some(track)
    }

    pub fn audio_tracks(&self) -> Vec<AudioTrack> {
        (0..self.audio_track_count())
            .filter_map(|i| self.audio_track(i))
            .collect()
    }

    // --- Subtitle track API ---

    pub fn subtitle_track_count(&self) -> i32 {
        self.pipeline.property::<i32>("n-text")
    }

    pub fn current_subtitle_track(&self) -> i32 {
        self.pipeline.property::<i32>("current-text")
    }

    pub fn set_current_subtitle_track(&self, index: i32) {
        self.pipeline.set_property("current-text", index);
        // Ensure the text flag is enabled when selecting a track
        self.set_text_flag(true);
    }

    pub fn disable_subtitles(&self) {
        self.set_text_flag(false);
    }

    pub fn subtitles_enabled(&self) -> bool {
        let flags = self.pipeline.property_value("flags");
        if let Ok(flags_value) = flags.get::<u32>() {
            const GST_PLAY_FLAG_TEXT: u32 = 1 << 2;
            flags_value & GST_PLAY_FLAG_TEXT != 0
        } else {
            true
        }
    }

    fn set_text_flag(&self, enable: bool) {
        let flags = self.pipeline.property_value("flags");
        if let Ok(flags_value) = flags.get::<u32>() {
            const GST_PLAY_FLAG_TEXT: u32 = 1 << 2;
            let new_flags = if enable {
                flags_value | GST_PLAY_FLAG_TEXT
            } else {
                flags_value & !GST_PLAY_FLAG_TEXT
            };
            self.pipeline.set_property("flags", new_flags);
        }
    }

    pub fn subtitle_track(&self, index: i32) -> Option<SubtitleTrack> {
        if index < 0 || index >= self.subtitle_track_count() {
            return None;
        }
        let tag_list: Option<gstreamer::TagList> =
            self.pipeline.emit_by_name("get-text-tags", &[&index]);
        let mut track = SubtitleTrack {
            index,
            language: None,
            language_name: None,
            codec: None,
        };
        if let Some(ref tl) = tag_list {
            track.language = tl.get::<tags::LanguageCode>().map(|t| t.get().to_string());
            track.language_name = tl.get::<tags::LanguageName>().map(|t| t.get().to_string());
            track.codec = tl
                .get::<tags::SubtitleCodec>()
                .or_else(|| tl.get::<tags::Codec>())
                .map(|t| t.get().to_string());
        }
        Some(track)
    }

    pub fn subtitle_tracks(&self) -> Vec<SubtitleTrack> {
        (0..self.subtitle_track_count())
            .filter_map(|i| self.subtitle_track(i))
            .collect()
    }

    pub fn is_eos(&self) -> bool {
        let bus = self.pipeline.bus().unwrap();
        bus.peek()
            .is_some_and(|msg| matches!(msg.view(), gstreamer::MessageView::Eos(_)))
    }
}

impl Drop for VideoPipeline {
    fn drop(&mut self) {
        let _ = self.pipeline.set_state(gstreamer::State::Null);
    }
}
