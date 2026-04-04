use crate::VideoError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaybackState {
    Stopped,
    Playing,
    Paused,
    Buffering,
}

#[derive(Debug)]
pub enum VideoEvent {
    StateChanged(PlaybackState),
    VolumeChanged { volume: f64, muted: bool },
    PlaybackRateChanged(f64),
    LoopingChanged(bool),
    AudioTrackChanged(i32),
    SubtitleTrackChanged(Option<i32>),
    EndOfStream,
    Error(VideoError),
}

/// Information about an audio track in the media.
#[derive(Debug, Clone)]
pub struct AudioTrack {
    /// Zero-based index of the track.
    pub index: i32,
    /// ISO-639 language code (e.g. "en", "de"), if available.
    pub language: Option<String>,
    /// Human-readable language name (e.g. "English"), if available.
    pub language_name: Option<String>,
    /// Codec description (e.g. "MPEG-4 AAC"), if available.
    pub codec: Option<String>,
    /// Bitrate in bits per second, if available.
    pub bitrate: Option<u32>,
    /// Number of audio channels, if available.
    pub channels: Option<i32>,
    /// Sample rate in Hz, if available.
    pub sample_rate: Option<i32>,
}

/// Information about a subtitle (text) track in the media.
#[derive(Debug, Clone)]
pub struct SubtitleTrack {
    /// Zero-based index of the track.
    pub index: i32,
    /// ISO-639 language code (e.g. "en", "de"), if available.
    pub language: Option<String>,
    /// Human-readable language name (e.g. "English"), if available.
    pub language_name: Option<String>,
    /// Codec/format description (e.g. "SubRip", "ASS"), if available.
    pub codec: Option<String>,
}
