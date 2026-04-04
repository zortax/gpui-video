use std::env;
use std::time::Duration;

use gpui::{
    App, AppContext, Bounds, Context, Entity, FocusHandle, Focusable, InteractiveElement,
    IntoElement, KeyBinding, ParentElement, Render, Styled, Window, WindowBounds, WindowOptions,
    actions, div, px, size,
};
use gpui_video::{VideoPlayer, VideoSource};

actions!(
    player,
    [TogglePlayback, SeekForward, SeekBackward, ToggleMute, Quit]
);

struct PlayerApp {
    player: Entity<VideoPlayer>,
    focus_handle: FocusHandle,
}

impl Focusable for PlayerApp {
    fn focus_handle(&self, _cx: &gpui::App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl Render for PlayerApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let player = self.player.clone();
        div()
            .track_focus(&self.focus_handle(cx))
            .key_context("Player")
            .size_full()
            .bg(gpui::black())
            .child(self.player.clone())
            .on_action({
                let player = player.clone();
                move |_: &TogglePlayback, _window, cx| {
                    player.update(cx, |p, cx| p.toggle_playback(cx));
                }
            })
            .on_action({
                let player = player.clone();
                move |_: &SeekForward, _window, cx| {
                    player.update(cx, |p, cx| {
                        if let Some(pos) = p.position() {
                            p.seek(pos + Duration::from_secs(10), cx);
                        }
                    });
                }
            })
            .on_action({
                let player = player.clone();
                move |_: &SeekBackward, _window, cx| {
                    player.update(cx, |p, cx| {
                        if let Some(pos) = p.position() {
                            p.seek(pos.saturating_sub(Duration::from_secs(10)), cx);
                        }
                    });
                }
            })
            .on_action({
                let player = player.clone();
                move |_: &ToggleMute, _window, cx| {
                    player.update(cx, |p, cx| p.toggle_mute(cx));
                }
            })
            .on_action(|_: &Quit, _window, cx| {
                cx.quit();
            })
    }
}

fn main() {
    let path = env::args()
        .nth(1)
        .expect("Usage: player <video-file-or-url>");

    env_logger::init();

    gpui_video::init().expect("Failed to initialize GStreamer");

    gpui_platform::application().run(move |cx: &mut App| {
        cx.bind_keys([
            KeyBinding::new("space", TogglePlayback, Some("Player")),
            KeyBinding::new("right", SeekForward, Some("Player")),
            KeyBinding::new("left", SeekBackward, Some("Player")),
            KeyBinding::new("m", ToggleMute, Some("Player")),
            KeyBinding::new("q", Quit, Some("Player")),
        ]);

        let bounds = Bounds::centered(None, size(px(1280.), px(720.)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..Default::default()
            },
            |window, cx| {
                let source = if path.contains("://") {
                    VideoSource::Uri(path.parse().expect("invalid URL"))
                } else {
                    VideoSource::File(path.clone().into())
                };

                let player = cx.new(|cx| {
                    let mut p = VideoPlayer::new(window, cx).expect("Failed to create player");
                    p.load(source, window, cx);
                    p
                });

                cx.new(|cx| {
                    let focus_handle = cx.focus_handle();

                    cx.subscribe(&player, |_this: &mut PlayerApp, _player, event, _cx| {
                        log::info!("Video event: {event:?}");
                    })
                    .detach();

                    cx.focus_self(window);

                    PlayerApp {
                        player,
                        focus_handle,
                    }
                })
            },
        )
        .unwrap();

        cx.activate(true);
    });
}
