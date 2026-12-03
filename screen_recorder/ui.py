"""Futuristic glass UI hosted in WebKitGTK."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from datetime import datetime
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")
try:
    gi.require_version("WebKit2", "4.1")
except ValueError:
    gi.require_version("WebKit2", "4.0")
from gi.repository import GLib, Gtk, WebKit2  # noqa: E402

from . import __version__
from .background import SegmentationUnavailable, apply_preview, ensure_segmenter
from .update import relaunch_installed_app, update_from_github
from .countdown import CountdownOverlay
from .effects import (
    CameraEffect,
    camera_capture_size,
    load_saved_look,
    remember_background_image,
    save_look,
)
from .devices import (
    PulseAudioMix,
    capture_backend,
    default_mic,
    default_system_monitor,
    display_name,
    is_webcam_mic,
    list_cameras,
    list_mics,
    list_system_monitors,
    prefer_mic,
    require_ffmpeg,
    screen_size,
    session_type,
    start_pulse_mix,
    stop_pulse_mix,
    wake_pulse_sources,
    wayland_portal_diagnostics,
)
from .hotkeys import HOTKEY_LABEL, bind_toggle_hotkey, unbind_toggle_hotkey
from .indicator import RecordIndicator, RecordingCameraOverlay
from .library import delete_all_recordings, delete_recording, list_recordings
from . import logs as applog
from .preview import (
    CAMERA_PREVIEW_PATH,
    PREVIEW_PATH,
    RECORD_PREVIEW_PATH,
    ScreenPreviewStream,
    camera_device_free,
    capture_camera_frame,
    release_camera_device,
)
from .recorder import RecordConfig, Recorder
from .storage import recording_budget
from . import sync as sync_store
from .teleprompter import TeleprompterOverlay
from .wayland import WaylandCapture, WaylandCaptureError

WEB_DIR = Path(__file__).resolve().parent / "web"
LIVE_PREVIEW_MS = 83
LIVE_CAMERA_PREVIEW_MS = 300
RECORD_PREVIEW_MS = 100
MAX_RESIDUAL_SYNC_MS = 500


class ScreenRecorderApp(Gtk.Application):
    def __init__(self) -> None:
        super().__init__(application_id="com.local.VMSS")
        self.recorder = Recorder()

    def do_activate(self) -> None:  # noqa: N802
        win = self.props.active_window
        if not win:
            win = MainWindow(application=self)
        win.present()


class MainWindow(Gtk.ApplicationWindow):
    def __init__(self, application: ScreenRecorderApp) -> None:
        super().__init__(application=application, title=f"VMSS {__version__}")
        self.app = application
        self.set_default_size(1100, 720)
        self.set_position(Gtk.WindowPosition.CENTER)

        logo_path = WEB_DIR / "assets" / "vmss-logo.png"
        if logo_path.is_file():
            try:
                self.set_icon_from_file(str(logo_path))
            except GLib.Error:
                pass

        self.output_dir = Path.home() / "Videos" / "Screen Recorder"
        self._timer_source: int | None = None
        self._live_preview_on = False
        self._live_preview_busy = False
        self._live_preview_source: int | None = None
        self._camera_preview_source: int | None = None
        self._idle_screen_stream = ScreenPreviewStream(PREVIEW_PATH)
        self._record_preview_on = False
        self._record_preview_source: int | None = None
        self._camera_preview_on = False
        self._camera_preview_device: str | None = None
        self._camera_effect = CameraEffect()
        self._camera_ready = True
        self._pending_start: dict | None = None
        self._start_wait_source: int | None = None
        self._start_wait_attempts = 0
        self._indicator = RecordIndicator(on_click=self._on_indicator_click)
        self._camera_overlay = RecordingCameraOverlay()
        self._closing_camera_window = False
        self._teleprompter = TeleprompterOverlay()
        self._countdown = CountdownOverlay(application=application)
        self._hotkey_bound = False
        self._pulse_mix: PulseAudioMix | None = None
        self._app_hold_count = 0
        self._active_audio_advance_ms = 0
        self._calibration_take = False
        self._capture_backend = capture_backend()
        self._wayland_capture: WaylandCapture | None = None
        self._updating = False

        self.webview = WebKit2.WebView()
        self.webview.connect("web-process-terminated", self._on_web_process_terminated)
        settings = self.webview.get_settings()
        settings.set_enable_developer_extras(False)
        settings.set_allow_file_access_from_file_urls(True)
        settings.set_allow_universal_access_from_file_urls(True)

        manager = self.webview.get_user_content_manager()
        manager.register_script_message_handler("pybridge")
        manager.connect("script-message-received::pybridge", self._on_js_message)

        # Inject bridge shim so app.js can call window.pybridge(...)
        bridge_js = WebKit2.UserScript(
            """
            window.pybridge = function(msg) {
              try {
                window.webkit.messageHandlers.pybridge.postMessage(msg);
              } catch (e) {
                console.error(e);
              }
            };
            """,
            WebKit2.UserContentInjectedFrames.TOP_FRAME,
            WebKit2.UserScriptInjectionTime.START,
            None,
            None,
        )
        manager.add_script(bridge_js)

        self.add(self.webview)
        self.webview.load_uri(WEB_DIR.joinpath("index.html").as_uri())
        self.connect("destroy", self._on_destroy)
        self.show_all()

        if self._capture_backend == "x11grab":
            self._hotkey_bound = bind_toggle_hotkey(self._on_hotkey_toggle)

        try:
            require_ffmpeg()
        except RuntimeError as exc:
            GLib.idle_add(self._js_status, str(exc))

    def _on_destroy(self, _widget: Gtk.Widget) -> None:
        self._set_live_preview(False)
        unbind_toggle_hotkey()
        self._countdown.destroy()
        self._indicator.destroy()
        self._camera_overlay.destroy()
        self._teleprompter.destroy()
        self._close_wayland_capture()
        if self.app.recorder.is_recording:
            self.app.recorder.stop()
        self._teardown_pulse_mix()

    def _close_wayland_capture(self) -> None:
        capture = self._wayland_capture
        self._wayland_capture = None
        if capture is not None:
            capture.close()

    def _on_web_process_terminated(
        self, _webview: WebKit2.WebView, reason: WebKit2.WebProcessTerminationReason
    ) -> None:
        """Record WebKit renderer crashes that would otherwise be silent."""
        self._emit_log(
            "error",
            "WebKit content process terminated",
            f"reason={reason!s} · the embedded preview/player stopped unexpectedly",
        )

    def _teardown_pulse_mix(self) -> None:
        if self._pulse_mix is not None:
            self._emit_log("info", "Tearing down Pulse audio mix", self._pulse_mix.monitor)
        stop_pulse_mix(self._pulse_mix)
        self._pulse_mix = None

    def _on_hotkey_toggle(self) -> None:
        # Keybinder may call from another context — hop onto GTK main loop.
        GLib.idle_add(self._hotkey_toggle_ui)

    def _on_indicator_click(self) -> None:
        """Clicking the floating edge indicator stops an active recording."""
        if self.app.recorder.is_recording:
            self._set_main_window_visible(True)
            self._js_busy("saving", "Saving recording", "Finalizing your take — please wait…")
            GLib.idle_add(self._stop_recording)

    def _hotkey_toggle_ui(self) -> bool:
        self._run_js("window.nexus && window.nexus.hotkeyToggle && window.nexus.hotkeyToggle();")
        return False

    def _on_js_message(self, _manager: WebKit2.UserContentManager, message: WebKit2.JavascriptResult) -> None:
        value = message.get_js_value()
        if value is None:
            return
        raw = value.to_string()
        # Some WebKit builds return a JSON-encoded string literal.
        if raw.startswith('"') and raw.endswith('"'):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError:
                pass
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return
        action = payload.get("action")
        if action == "ready" or action == "refresh":
            self._push_devices()
            if action == "ready":
                self._set_live_preview(True)
                self._run_js(
                    "window.nexus && window.nexus.setHotkeyInfo && window.nexus.setHotkeyInfo("
                    f"{json.dumps({'label': HOTKEY_LABEL, 'bound': self._hotkey_bound})}"
                    ");"
                )
                self._run_js(
                    "window.nexus && window.nexus.setVersion && window.nexus.setVersion("
                    f"{json.dumps(__version__)}"
                    ");"
                )
                self._emit_log(
                    "info",
                    "VMSS started",
                    f"version={__version__} · display={display_name()} · log={applog.log_path()}",
                )
            self._push_library()
            self._push_logs()
            if action == "ready":
                self._push_look()
        elif action == "list_recordings":
            self._push_library()
        elif action == "list_logs":
            self._push_logs()
        elif action == "clear_logs":
            applog.clear_logs()
            self._push_logs()
            self._js_status("Logs cleared.")
        elif action == "client_log":
            self._emit_log(
                str(payload.get("level") or "error"),
                str(payload.get("message") or "UI error"),
                str(payload.get("detail") or ""),
            )
        elif action == "delete_recording":
            self._delete_recording(payload.get("path"))
        elif action == "delete_all_recordings":
            self._delete_all_recordings()
        elif action == "live_preview":
            self._set_live_preview(bool(payload.get("on", False)))
        elif action == "camera_preview":
            self._camera_preview_on = bool(payload.get("on", False))
            device = payload.get("device")
            self._camera_preview_device = device if device else None
            self._camera_effect = CameraEffect.from_payload(payload)
            self._warn_if_background_unavailable()
            self._set_camera_preview_timer()
            if not self._camera_preview_on:
                self._run_js("window.nexus && window.nexus.setLiveCameraFrame(null);")
        elif action == "save_look":
            save_look(CameraEffect.from_payload(payload))
        elif action == "browse_background":
            self._browse_background()
        elif action == "get_sync_profile":
            self._push_sync_profile(payload)
        elif action == "save_sync_profile":
            self._save_sync_profile(payload)
        elif action == "reset_sync_profile":
            self._reset_sync_profile(payload)
        elif action == "browse":
            self._browse_folder()
        elif action == "update":
            self._update_from_github()
        elif action == "teleprompter_start":
            self._start_teleprompter(payload)
        elif action == "start":
            self._begin_start_with_countdown(payload)
        elif action == "start_calibration":
            payload["calibration"] = True
            # Calibration establishes the direct camera + microphone baseline.
            # The optional Pulse loopback mix is tested separately afterward.
            payload["include_system"] = False
            payload["audio_advance_ms"] = 0
            self._begin_start_with_countdown(payload)
        elif action == "stop":
            if self._countdown.is_running:
                self._countdown.cancel()
                self._pending_start = None
                self._teleprompter.hide()
                self._close_wayland_capture()
                self._teardown_pulse_mix()
                self._set_main_window_visible(True)
                self._set_live_preview(True)
                self._js_busy(None, "Countdown cancelled.")
                return
            self._js_busy("saving", "Saving recording", "Finalizing your take — please wait…")
            GLib.idle_add(self._stop_recording)
        elif action == "open_file":
            self._open_path(payload.get("path"), reveal=False)
        elif action == "open_location":
            self._open_path(payload.get("path"), reveal=True)
        elif action == "open_fullscreen_player":
            self._open_fullscreen_player(payload.get("path"))

    def _begin_start_with_countdown(self, payload: dict) -> None:
        """Fullscreen 3-2-1 while devices prep; recording starts the moment it ends."""
        if self.app.recorder.is_recording or self._countdown.is_running:
            return
        if self._pending_start is not None:
            return

        payload = dict(payload)
        if bool(payload.get("include_screen", True)) and self._capture_backend == "unsupported":
            message = (
                "Desktop capture requires an X11 or Wayland session. "
                "Set XDG_SESSION_TYPE and log in to a graphical desktop."
            )
            self._emit_log("error", "Unsupported capture session", message)
            self._js_busy(None, message)
            return
        if bool(payload.get("include_screen", True)) and self._capture_backend == "portal":
            self._js_busy(
                "starting",
                "Choose what to capture",
                "Select a screen or window in your desktop’s sharing dialog.",
            )
            try:
                self._close_wayland_capture()
                capture = WaylandCapture.select_source()
            except WaylandCaptureError as exc:
                self._emit_log("error", "Wayland screen selection failed", str(exc))
                self._js_busy(None, str(exc))
                return
            self._wayland_capture = capture
            source = capture.source
            payload["_wayland_capture"] = capture
            payload["wayland_screen_width"] = source.width
            payload["wayland_screen_height"] = source.height
            self._emit_log(
                "info",
                "Wayland source selected",
                f"PipeWire node={source.node_id} size={source.width}x{source.height}",
            )

        self._calibration_take = bool(payload.get("calibration", False))
        session_kind = "calibration" if self._calibration_take else "record"
        t0 = applog.begin_session(session_kind)
        self._emit_log("info", f"Diag session begin ({session_kind})", f"t0={t0}")
        self._emit_log(
            "info",
            "Countdown started",
            (
                f"screen={bool(payload.get('include_screen', True))} "
                f"camera={bool(payload.get('include_camera', False))} "
                f"mic={bool(payload.get('include_mic', True))} "
                f"system={bool(payload.get('include_system', True))} "
                f"cam={payload.get('camera_device') or '-'} "
                f"mic_dev={payload.get('mic_device') or '-'} "
                f"sys_dev={payload.get('system_device') or '-'} "
                f"out={payload.get('output_dir') or self.output_dir}"
            ),
        )

        self._pending_start = dict(payload)
        camera_only = not bool(payload.get("include_screen", True)) and bool(
            payload.get("include_camera")
        )
        self._camera_only_take = camera_only
        if camera_only:
            self._camera_overlay.show_camera_window(
                str(CAMERA_PREVIEW_PATH),
                on_close=self._on_camera_window_closed,
            )
        self._camera_preview_on = False
        self._camera_preview_device = None
        self._set_live_preview(False)
        self._camera_ready = False
        cam = payload.get("camera_device") if payload.get("include_camera") else None
        self._emit_log(
            "info",
            "Idle preview stopped",
            f"camera_to_free={cam or '(none)'}",
        )

        def prepare() -> None:
            # Resolve mic + wake Pulse during countdown so start is instant.
            pending = dict(payload)
            try:
                mic_device = pending.get("mic_device")
                system_device = pending.get("system_device")
                self._emit_log("info", "Device prep begin")
                if pending.get("include_mic", True):
                    mics = list_mics()
                    chosen = next((m for m in mics if m.name == mic_device), None)
                    if chosen is None or is_webcam_mic(chosen):
                        better = prefer_mic(mics)
                        if better is not None:
                            self._emit_log(
                                "warn",
                                "Mic replaced (avoid webcam mic)",
                                f"was={mic_device or '-'} → now={better.name}",
                            )
                            pending["mic_device"] = better.name
                            mic_device = better.name
                    else:
                        self._emit_log("info", "Mic kept", mic_device or "-")
                if pending.get("include_mic", True) or pending.get("include_system", True):
                    self._emit_log(
                        "info",
                        "Waking Pulse sources",
                        f"mic={mic_device if pending.get('include_mic', True) else '-'} "
                        f"system={system_device if pending.get('include_system', True) else '-'}",
                    )
                    wake_pulse_sources(
                        mic_device if pending.get("include_mic", True) else None,
                        system_device if pending.get("include_system", True) else None,
                    )
                    self._emit_log("info", "Pulse sources awake")

                # Mic + system → one Pulse mix (same realtime clock). ffmpeg captures that.
                want_mic = bool(pending.get("include_mic", True)) and bool(mic_device)
                want_sys = bool(pending.get("include_system", True)) and bool(system_device)
                if want_mic and want_sys:
                    self._emit_log(
                        "info",
                        "Building Pulse mic+system mix",
                        f"mic={mic_device} system={system_device}",
                    )
                    mix = start_pulse_mix(mic_device, system_device, system_volume=0.55)
                    if mix is None:
                        raise RuntimeError("Could not create Pulse audio mix for mic+system")
                    pending["audio_device"] = mix.monitor
                    pending["pulse_mix_ids"] = mix.module_ids
                    self._emit_log(
                        "info",
                        "Pulse mix ready",
                        f"capture={mix.monitor} modules={mix.module_ids}",
                    )
                elif want_mic:
                    pending["audio_device"] = mic_device
                    self._emit_log("info", "Audio capture = mic only", mic_device or "-")
                elif want_sys:
                    pending["audio_device"] = system_device
                    self._emit_log("info", "Audio capture = system only", system_device or "-")
                else:
                    pending["audio_device"] = None
                    self._emit_log("info", "Audio capture disabled")

                if cam:
                    self._emit_log("info", "Releasing camera for record", cam)
                    release_camera_device(cam, settle=0.35)
                    freed = False
                    for attempt in range(8):
                        if camera_device_free(cam):
                            freed = True
                            self._emit_log(
                                "info",
                                "Camera free",
                                f"attempts={attempt + 1}",
                            )
                            break
                        release_camera_device(cam, settle=0.2)
                    if not freed:
                        release_camera_device(cam, settle=0.4)
                        self._emit_log(
                            "warn",
                            "Camera may still be busy",
                            f"device={cam} free={camera_device_free(cam)}",
                        )
                else:
                    self._emit_log("info", "No camera to release")
            except Exception as exc:  # noqa: BLE001
                self._emit_log("error", "Device prep failed", str(exc))
                GLib.idle_add(self._teardown_pulse_mix)
            finally:
                GLib.idle_add(self._finish_prepare, pending)

        threading.Thread(target=prepare, daemon=True).start()
        self._js_busy("countdown", "Get ready", "Countdown on screen — recording starts after 3…")
        # Prepare and show the script before the countdown so it is ready to read
        # the moment the user starts their take.
        if self._teleprompter.prepare(
            str(payload.get("teleprompter_html") or ""),
            payload.get("teleprompter_speed", 42),
        ):
            self._teleprompter.show(auto_scroll=False)
        # Hide the app. A camera-only take keeps you in a normal window, with the
        # countdown drawn on that picture. Screen recordings use the desktop countdown.
        self._set_main_window_visible(False)
        if camera_only:
            self._countdown.run(
                on_finished=self._after_countdown,
                on_number=self._camera_overlay.set_countdown,
            )
        else:
            self._countdown.run(on_finished=self._after_countdown)

    def _start_teleprompter(self, payload: dict) -> None:
        """Show the script overlay without starting a recording."""
        if self._teleprompter.prepare(
            str(payload.get("teleprompter_html") or ""),
            payload.get("teleprompter_speed", 42),
        ):
            self._teleprompter.show()
            self._js_status("Teleprompter started. Use × on it to close.")
        else:
            self._js_status("Paste or type a script before starting the teleprompter.")

    def _on_camera_window_closed(self) -> None:
        if self._closing_camera_window:
            return
        self._closing_camera_window = True
        try:
            if self._countdown.is_running:
                self._countdown.cancel()
                self._pending_start = None
                self._teardown_pulse_mix()
                self._camera_overlay.hide()
                self._set_main_window_visible(True)
                self._set_live_preview(True)
                self._js_busy(None, "Recording cancelled.")
                return
            if self.app.recorder.is_recording:
                self._stop_recording()
        finally:
            self._closing_camera_window = False

    def _set_main_window_visible(self, visible: bool) -> None:
        """Show/hide the UI without letting Gtk.Application quit (no windows left)."""
        if visible:
            self.show()
            self.present()
            while self._app_hold_count > 0:
                self.app.release()
                self._app_hold_count -= 1
            self._emit_log("info", "Main window shown")
        else:
            # hold() keeps the process alive while the only ApplicationWindow is hidden.
            if self._app_hold_count == 0:
                self.app.hold()
                self._app_hold_count = 1
            self.hide()
            self._emit_log("info", "Main window hidden for countdown")

    def _finish_prepare(self, pending: dict) -> bool:
        mix_ids = pending.pop("pulse_mix_ids", None)
        if mix_ids is not None and pending.get("audio_device"):
            self._pulse_mix = PulseAudioMix(
                monitor=str(pending["audio_device"]),
                module_ids=list(mix_ids),
            )
        if self._pending_start is not None:
            self._pending_start = pending
        self._camera_ready = True
        self._emit_log(
            "info",
            "Device prep done",
            (
                f"mic={pending.get('mic_device') or '-'} "
                f"system={pending.get('system_device') or '-'} "
                f"camera={pending.get('camera_device') or '-'} "
                f"audio={pending.get('audio_device') or '-'} "
                f"countdown_still_running={self._countdown.is_running}"
            ),
        )
        return False

    def _after_countdown(self) -> None:
        # No post-countdown “opening devices” spinner — prep already ran.
        self._js_busy(None)
        self._emit_log(
            "info",
            "Countdown finished",
            f"camera_ready={self._camera_ready} pending={self._pending_start is not None}",
        )
        if self._pending_start is None:
            self._emit_log("warn", "Countdown ended with nothing pending — restoring preview")
            self._teardown_pulse_mix()
            self._camera_overlay.hide()
            self._set_main_window_visible(True)
            self._set_live_preview(True)
            return
        if self._start_wait_source is not None:
            GLib.source_remove(self._start_wait_source)
        self._start_wait_attempts = 0
        # Only wait quietly if camera release is still finishing (usually already done).
        self._start_wait_source = GLib.timeout_add(50, self._start_when_ready)

    def _queue_start_recording(self, payload: dict) -> None:
        """Legacy entry — prefer countdown path; kept for any direct callers."""
        self._begin_start_with_countdown(payload)

    def _start_when_ready(self) -> bool:
        self._start_wait_attempts += 1
        payload = self._pending_start
        needs_cam = bool(payload and payload.get("include_camera") and payload.get("camera_device"))
        # Quiet wait only — no loading UI. Cap ~1.5s then start anyway.
        if needs_cam and not self._camera_ready and self._start_wait_attempts < 30:
            if self._start_wait_attempts in (1, 10, 20):
                self._emit_log(
                    "info",
                    "Waiting for camera prep",
                    f"attempt={self._start_wait_attempts}",
                )
            return True
        if self._live_preview_busy and self._start_wait_attempts < 20:
            if self._start_wait_attempts in (1, 10):
                self._emit_log(
                    "info",
                    "Waiting for idle preview to finish",
                    f"attempt={self._start_wait_attempts}",
                )
            return True

        waited_ms = self._start_wait_attempts * 50
        self._start_wait_source = None
        self._pending_start = None
        if payload is not None:
            self._emit_log(
                "info",
                "Launching ffmpeg now",
                f"post_countdown_wait≈{waited_ms}ms camera_ready={self._camera_ready}",
            )
            self._start_recording(payload, devices_prepped=True)
        return False

    def _set_live_preview(self, enabled: bool) -> None:
        self._live_preview_on = enabled
        if enabled:
            if self._capture_backend == "portal":
                # Wayland desktop pixels require a user-authorized portal
                # session. The selected stream is used for recording; no X11
                # fallback is attempted before the user grants permission.
                self._run_js("window.nexus && window.nexus.setLiveFrame(null);")
                self._set_camera_preview_timer()
                return
            try:
                self._idle_screen_stream.start()
            except RuntimeError as exc:
                self._emit_log("warn", "Idle preview stream unavailable", str(exc))
            if self._live_preview_source is None:
                # The persistent ffmpeg stream updates this JPEG independently
                # of camera snapshots, so the screen preview is not blocked by
                # opening a V4L2 device.
                GLib.idle_add(self._push_live_screen_frame)
                self._live_preview_source = GLib.timeout_add(
                    LIVE_PREVIEW_MS, self._push_live_screen_frame
                )
            self._set_camera_preview_timer()
        else:
            if self._live_preview_source is not None:
                GLib.source_remove(self._live_preview_source)
                self._live_preview_source = None
            if self._camera_preview_source is not None:
                GLib.source_remove(self._camera_preview_source)
                self._camera_preview_source = None
            self._idle_screen_stream.stop()
            self._run_js(
                "window.nexus && window.nexus.setLiveFrame(null);"
                "window.nexus && window.nexus.setLiveCameraFrame(null);"
            )

    def _set_record_preview(self, enabled: bool) -> None:
        """Push the composed recording JPEG into the UI while ffmpeg is capturing."""
        self._record_preview_on = enabled
        if enabled:
            if self._record_preview_source is None:
                self._record_preview_source = GLib.timeout_add(
                    RECORD_PREVIEW_MS, self._push_record_preview
                )
        else:
            if self._record_preview_source is not None:
                GLib.source_remove(self._record_preview_source)
                self._record_preview_source = None

    def _push_record_preview(self) -> bool:
        if not self._record_preview_on or not self.app.recorder.is_recording:
            return bool(self._record_preview_on)
        path = RECORD_PREVIEW_PATH
        try:
            if path.exists() and path.stat().st_size > 800:
                uri = f"{path.resolve().as_uri()}?t={path.stat().st_mtime_ns}"
                self._run_js(
                    f"window.nexus && window.nexus.setLiveFrame({json.dumps(uri)});"
                )
        except OSError:
            pass
        return True

    def _push_live_screen_frame(self) -> bool:
        if (
            not self._live_preview_on
            or self.app.recorder.is_recording
            or self._pending_start is not None
        ):
            return bool(self._live_preview_on)
        try:
            if PREVIEW_PATH.exists() and PREVIEW_PATH.stat().st_size > 800:
                uri = f"{PREVIEW_PATH.resolve().as_uri()}?t={PREVIEW_PATH.stat().st_mtime_ns}"
                self._run_js(f"window.nexus && window.nexus.setLiveFrame({json.dumps(uri)});")
        except OSError:
            pass
        return True

    def _set_camera_preview_timer(self) -> None:
        if self._camera_preview_source is not None:
            GLib.source_remove(self._camera_preview_source)
            self._camera_preview_source = None
        if not self._live_preview_on or not self._camera_preview_on:
            return
        GLib.idle_add(self._grab_live_camera_frame)
        self._camera_preview_source = GLib.timeout_add(
            LIVE_CAMERA_PREVIEW_MS, self._grab_live_camera_frame
        )

    def _grab_live_camera_frame(self) -> bool:
        if (
            not self._live_preview_on
            or self.app.recorder.is_recording
            or self._pending_start is not None
        ):
            return bool(self._live_preview_on)
        if self._live_preview_busy:
            return True
        self._live_preview_busy = True
        camera_device = self._camera_preview_device
        if not camera_device:
            self._live_preview_busy = False
            return False

        effect = self._camera_effect

        def work() -> None:
            cam_path = capture_camera_frame(camera_device, CAMERA_PREVIEW_PATH)
            shown = cam_path
            if cam_path is not None and effect.affects_picture:
                try:
                    shown = apply_preview(cam_path, effect)
                except SegmentationUnavailable:
                    shown = cam_path
                except Exception:  # noqa: BLE001
                    shown = cam_path
            GLib.idle_add(self._on_live_camera_frame, shown)

        threading.Thread(target=work, daemon=True).start()
        return True

    def _on_live_camera_frame(self, cam_path: Path | None) -> bool:
        self._live_preview_busy = False
        if not self._live_preview_on:
            return False
        if self._camera_preview_on and cam_path is not None:
            uri = f"{cam_path.resolve().as_uri()}?t={cam_path.stat().st_mtime_ns}"
            self._run_js(f"window.nexus && window.nexus.setLiveCameraFrame({json.dumps(uri)});")
        elif not self._camera_preview_on:
            self._run_js("window.nexus && window.nexus.setLiveCameraFrame(null);")
        return False

    def _run_js(self, script: str) -> None:
        self.webview.run_javascript(script, None, None, None)

    def _js_status(self, text: str) -> bool:
        self._run_js(f"window.nexus && window.nexus.setStatus({json.dumps(text)});")
        return False

    def _js_busy(self, mode: str | None, title: str = "", detail: str = "") -> None:
        if mode:
            self._run_js(
                "window.nexus && window.nexus.setBusy("
                f"{json.dumps(mode)}, {json.dumps(title)}, {json.dumps(detail)}"
                ");"
            )
        else:
            self._run_js("window.nexus && window.nexus.clearBusy && window.nexus.clearBusy();")
            if title:
                self._js_status(title)

    def _emit_log(self, level: str, message: str, detail: str = "") -> None:
        entry = applog.log(level, message, detail)

        def push() -> bool:
            self._run_js(f"window.nexus && window.nexus.appendLog({json.dumps(entry)});")
            return False

        # Safe from countdown prep worker threads.
        GLib.idle_add(push)

    def _push_logs(self) -> None:
        items = applog.list_logs()
        self._run_js(
            "window.nexus && window.nexus.setLogs("
            f"{json.dumps(items)}, {json.dumps(str(applog.log_path()))}"
            ");"
        )

    def _device_snapshot(self) -> dict:
        width, height = screen_size()
        cams = list_cameras()
        mics = list_mics()
        systems = list_system_monitors()
        mic = default_mic()
        system = default_system_monitor()
        budget = recording_budget(self.output_dir)
        return {
            "display": "Wayland portal" if self._capture_backend == "portal" else display_name(),
            "screen": f"{width}×{height}",
            "session": session_type(),
            "capture_backend": self._capture_backend,
            "wayland_portal": (
                wayland_portal_diagnostics() if self._capture_backend == "portal" else None
            ),
            "cameras": [{"path": c.path, "name": c.name} for c in cams],
            "mics": [{"name": m.name, "label": m.description} for m in mics],
            "systems": [{"name": s.name, "label": s.description} for s in systems],
            "mic": mic.name if mic else None,
            "system": system.name if system else None,
            "output_dir": str(self.output_dir),
            "budget": budget,
        }

    @staticmethod
    def _sync_profile(payload: dict, mic_device: str | None = None) -> dict:
        return sync_store.profile_for(
            camera_device=payload.get("camera_device"),
            mic_device=mic_device or payload.get("mic_device"),
            include_camera=bool(payload.get("include_camera", False)),
            include_system=bool(payload.get("include_system", True)),
            include_screen=bool(payload.get("include_screen", True)),
        )

    def _push_sync_profile(self, payload: dict) -> None:
        profile = self._sync_profile(payload)
        saved = sync_store.lookup(profile)
        stored_advance = int(saved.get("audio_advance_ms", 0)) if saved else 0
        requires_review = abs(stored_advance) > MAX_RESIDUAL_SYNC_MS
        # Large historic values mask a capture-path defect. Keep them on disk for
        # diagnostics, but never silently apply them to the repaired baseline.
        advance = 0 if requires_review else stored_advance
        data = {
            "audio_advance_ms": advance,
            "saved": saved is not None and not requires_review,
            "requires_review": requires_review,
            "identity": profile["identity"],
        }
        self._run_js(f"window.nexus && window.nexus.setSyncProfile({json.dumps(data)});")

    def _save_sync_profile(self, payload: dict) -> None:
        try:
            advance = int(payload.get("audio_advance_ms", 0))
        except (TypeError, ValueError):
            self._js_status("Audio sync must be a whole number of milliseconds.")
            return
        if abs(advance) > MAX_RESIDUAL_SYNC_MS:
            self._js_status(
                f"Offsets above ±{MAX_RESIDUAL_SYNC_MS}ms indicate a capture problem. "
                "Run the direct-mic clap test instead of saving this value."
            )
            return
        profile = self._sync_profile(payload)
        sync_store.save(profile, advance)
        self._emit_log(
            "info",
            "Audio sync calibration saved",
            f"audio_advance_ms={advance} · profile={profile['key']}",
        )
        self._push_sync_profile(payload)
        self._js_status(f"Saved audio sync: {advance:+d}ms.")

    def _reset_sync_profile(self, payload: dict) -> None:
        profile = self._sync_profile(payload)
        removed = sync_store.remove(profile)
        self._emit_log(
            "info",
            "Audio sync calibration reset",
            f"profile={profile['key']} removed={removed}",
        )
        self._push_sync_profile(payload)
        self._js_status("Audio sync reset to 0ms for this capture setup.")

    @staticmethod
    def _audio_advance_from_payload(payload: dict) -> int:
        try:
            value = int(payload.get("audio_advance_ms", 0))
        except (TypeError, ValueError):
            value = 0
        return max(-MAX_RESIDUAL_SYNC_MS, min(MAX_RESIDUAL_SYNC_MS, value))

    def _push_devices(self) -> None:
        data = self._device_snapshot()
        self._run_js(f"window.nexus && window.nexus.setDevices({json.dumps(data)});")

    def _push_library(self) -> None:
        items = list_recordings(self.output_dir)
        self._run_js(
            "window.nexus && window.nexus.setRecordings("
            f"{json.dumps(items)}, {json.dumps(str(self.output_dir))}"
            ");"
        )

    def _delete_recording(self, path_str: str | None) -> None:
        if not path_str:
            self._js_status("No recording selected.")
            return
        try:
            delete_recording(path_str, self.output_dir)
        except Exception as exc:  # noqa: BLE001
            self._emit_log("error", "Could not delete recording", str(exc))
            self._js_busy(None, f"Could not delete: {exc}")
            return
        # If the deleted file was being previewed, clear preview in the UI.
        self._run_js(
            f"window.nexus && window.nexus.recordingDeleted({json.dumps(path_str)});"
        )
        self._push_library()
        self._js_busy(None, "Recording deleted.")

    def _delete_all_recordings(self) -> None:
        try:
            deleted = delete_all_recordings(self.output_dir)
        except Exception as exc:  # noqa: BLE001
            self._emit_log("error", "Could not delete recordings", str(exc))
            self._js_busy(None, f"Could not delete recordings: {exc}")
            return
        self._run_js(
            "window.nexus && window.nexus.recordingsDeleted("
            f"{json.dumps(deleted)});"
        )
        self._push_library()
        self._js_busy(None, f"Deleted {len(deleted)} recording(s).")

    def _warn_if_background_unavailable(self) -> None:
        effect = self._camera_effect
        if not effect.needs_segmentation:
            return
        try:
            effect.validate()
            ensure_segmenter()
        except (RuntimeError, SegmentationUnavailable) as exc:
            self._js_status(str(exc))

    def _browse_background(self) -> None:
        dialog = Gtk.FileChooserDialog(
            title="Choose background image",
            parent=self,
            action=Gtk.FileChooserAction.OPEN,
        )
        dialog.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, "Select", Gtk.ResponseType.OK)
        image_filter = Gtk.FileFilter()
        image_filter.set_name("Images")
        image_filter.add_mime_type("image/png")
        image_filter.add_mime_type("image/jpeg")
        image_filter.add_pattern("*.png")
        image_filter.add_pattern("*.jpg")
        image_filter.add_pattern("*.jpeg")
        dialog.add_filter(image_filter)
        saved_image = str(load_saved_look().get("background_image") or "")
        start_in = Path(saved_image).parent if saved_image else Path.home() / "Pictures"
        if start_in.is_dir():
            dialog.set_current_folder(str(start_in))
        response = dialog.run()
        if response == Gtk.ResponseType.OK and dialog.get_filename():
            try:
                stored = remember_background_image(Path(dialog.get_filename()))
            except OSError as exc:
                self._js_status(f"Could not save that image: {exc}")
            else:
                current = CameraEffect.from_payload(load_saved_look())
                current.background = "image"
                current.background_image = str(stored)
                save_look(current)
                self._run_js(
                    "window.nexus && window.nexus.setBackgroundImage("
                    f"{json.dumps(str(stored))});"
                )
        dialog.destroy()

    def _push_look(self) -> None:
        self._run_js(
            "window.nexus && window.nexus.setLook && window.nexus.setLook("
            f"{json.dumps(load_saved_look())});"
        )

    def _update_from_github(self) -> None:
        if self._updating:
            return
        if self.app.recorder.is_recording or self._countdown.is_running:
            self._js_busy(None, "Stop the recording before updating.")
            return
        self._updating = True

        def work() -> None:
            try:
                update_from_github()
            except Exception as exc:  # noqa: BLE001
                GLib.idle_add(self._finish_update, False, str(exc) or exc.__class__.__name__)
                return
            GLib.idle_add(self._finish_update, True, "")

        threading.Thread(target=work, daemon=True).start()

    def _finish_update(self, ok: bool, detail: str) -> bool:
        self._updating = False
        if not ok:
            self._emit_log("error", "Update failed", detail)
            self._js_busy(None, f"Update failed: {detail}")
            return False
        self._emit_log("info", "Update installed", "Restarting VMSS")
        self._js_status("Updated. Restarting VMSS…")
        relaunch_installed_app()
        self.app.quit()
        return False

    def _browse_folder(self) -> None:
        dialog = Gtk.FileChooserDialog(
            title="Choose output folder",
            parent=self,
            action=Gtk.FileChooserAction.SELECT_FOLDER,
        )
        dialog.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, "Select", Gtk.ResponseType.OK)
        dialog.set_current_folder(str(self.output_dir))
        response = dialog.run()
        if response == Gtk.ResponseType.OK:
            self.output_dir = Path(dialog.get_filename())
            self._run_js(
                f"window.nexus && window.nexus.setOutputDir({json.dumps(str(self.output_dir))});"
            )
            self._push_library()
        dialog.destroy()

    def _start_recording(self, payload: dict, *, devices_prepped: bool = False) -> None:
        snap = self._device_snapshot()
        try:
            out = Path(payload.get("output_dir") or self.output_dir)
            self.output_dir = out
            budget = recording_budget(out)
            if budget["max_seconds"] <= 0:
                self._emit_log("error", "Not enough free disk space to record.")
                self._js_busy(None, "Not enough free disk space to record.")
                self._close_wayland_capture()
                self._camera_overlay.hide()
                self._set_main_window_visible(True)
                self._set_live_preview(True)
                return
            mic_device = payload.get("mic_device") or snap["mic"]
            system_device = payload.get("system_device") or snap["system"]
            self._emit_log(
                "info",
                "Building record config",
                (
                    f"prepped={devices_prepped} display={snap.get('display')} "
                    f"screen={snap.get('screen')} "
                    f"include_screen={bool(payload.get('include_screen', True))} "
                    f"include_camera={bool(payload.get('include_camera', False))} "
                    f"include_mic={bool(payload.get('include_mic', True))} "
                    f"include_system={bool(payload.get('include_system', True))}"
                ),
            )
            if not devices_prepped:
                # After a webcam is plugged in, Pulse often switches the default mic
                # to the camera — that device commonly adds a buzzing / vibration noise.
                if payload.get("include_mic", True):
                    mics = list_mics()
                    chosen = next((m for m in mics if m.name == mic_device), None)
                    if chosen is None or is_webcam_mic(chosen):
                        better = prefer_mic(mics)
                        if better is not None:
                            mic_device = better.name
                if payload.get("include_mic", True) or payload.get("include_system", True):
                    wake_pulse_sources(
                        mic_device if payload.get("include_mic", True) else None,
                        system_device if payload.get("include_system", True) else None,
                    )
            teleprompter_enabled = self._teleprompter.prepare(
                str(payload.get("teleprompter_html") or ""),
                payload.get("teleprompter_speed", 42),
            )
            wayland_capture = payload.get("_wayland_capture")
            source = wayland_capture.source if isinstance(wayland_capture, WaylandCapture) else None
            effect = CameraEffect.from_payload(payload)
            if payload.get("include_camera"):
                effect.validate()
            config = RecordConfig(
                output_dir=out,
                include_screen=bool(payload.get("include_screen", True)),
                include_camera=bool(payload.get("include_camera", False)),
                include_mic=bool(payload.get("include_mic", True)),
                include_system=bool(payload.get("include_system", True)),
                camera_device=payload.get("camera_device"),
                mic_device=mic_device,
                system_device=system_device,
                audio_device=payload.get("audio_device"),
                display=snap["display"],
                screen_backend="rawvideo" if source is not None else self._capture_backend,
                screen_width=source.width if source is not None else None,
                screen_height=source.height if source is not None else None,
                audio_advance_ms=self._audio_advance_from_payload(payload),
                screen_mask_rect=None,
                effect=effect,
            )
            self._active_audio_advance_ms = config.audio_advance_ms
            # If prep skipped mix (legacy path), build it now.
            if (
                config.include_mic
                and config.include_system
                and not config.audio_device
            ):
                mix = start_pulse_mix(mic_device, system_device, system_volume=0.55)
                if mix is None:
                    raise RuntimeError("Could not create Pulse audio mix for mic+system")
                self._pulse_mix = mix
                config.audio_device = mix.monitor
                self._emit_log("info", "Pulse mix ready (late)", mix.monitor)
            elif not config.audio_device:
                if config.include_mic:
                    config.audio_device = mic_device
                elif config.include_system:
                    config.audio_device = system_device

            path, cmd_summary = self.app.recorder.start(
                config, on_stopped=self._on_ffmpeg_stopped
            )
            if isinstance(wayland_capture, WaylandCapture):
                wayland_capture.set_frame_callback(self.app.recorder.write_video_frame)
            self._emit_log(
                "info",
                "Recording started",
                f"file={path} · screen={config.include_screen} · camera={config.include_camera} "
                f"· look={config.effect.describe()} "
                f"· mic={config.mic_device or '-'} · system={config.system_device or '-'} "
                f"· audio={config.audio_device or '-'}",
            )
            self._emit_log(
                "info",
                "Capture timeline plan",
                cmd_summary.get("timeline", ""),
            )
            self._emit_log(
                "info",
                "Low-latency capture profile",
                cmd_summary.get("capture_profile", ""),
            )
            self._emit_log(
                "info",
                "Screen capture will open",
                (
                    f"{'PipeWire portal rawvideo' if config.screen_backend == 'rawvideo' else 'x11grab'} "
                    f"display={config.display} "
                    f"size={f'{config.screen_width}x{config.screen_height}' if config.screen_width else snap.get('screen')} "
                    f"fps={config.fps} "
                    f"spawn={cmd_summary.get('spawn_iso', '-')} "
                    f"(after pre-warmed audio)"
                    if config.include_screen
                    else "disabled"
                ),
            )
            cap = config.camera_feed_size or camera_capture_size(
                config.include_screen, config.camera_device
            )
            self._emit_log(
                "info",
                "Camera capture will open",
                (
                    f"v4l2 device={config.camera_device} wallclock=yes "
                    f"cap={cap[0]}x{cap[1]} "
                    f"@30fps mjpeg · "
                    f"{'passthrough (no fps lock)' if config.camera_feed and not config.include_screen else f'filter_fps={config.fps}'} "
                    f"pip={config.camera_width}x{config.camera_height}"
                    if config.include_camera
                    else "disabled"
                ),
            )
            audio_note = (
                "FIRST input — mix already running"
                if config.audio_device and "vmss_mix" in config.audio_device
                else "FIRST input — direct mic/system (no mix)"
            )
            self._emit_log(
                "info",
                "Audio capture will open",
                (
                    f"pulse device={config.audio_device} wallclock=yes ({audio_note})"
                    if config.audio_device
                    else "disabled"
                ),
            )
            self._emit_log(
                "info",
                "Lip-sync audio lead",
                (
                    f"audio_advance_ms={cmd_summary.get('audio_lead_ms', '?')} "
                    "(positive moves sound earlier; negative moves it later)"
                ),
            )
            self._emit_log(
                "info",
                "A/V sync strategy",
                cmd_summary.get("sync_notes", ""),
            )
            self._emit_log("info", "ffmpeg inputs", cmd_summary.get("inputs", ""))
            self._emit_log("info", "ffmpeg filter", cmd_summary.get("filter", ""))
            self._emit_log("info", "ffmpeg argv", cmd_summary.get("command", ""))
        except Exception as exc:  # noqa: BLE001
            self._emit_log("error", "Could not start recording", str(exc) or repr(exc))
            self.app.recorder.close_camera_feed()
            self._teleprompter.hide()
            self._close_wayland_capture()
            self._teardown_pulse_mix()
            self._js_busy(None, f"Could not start: {exc}")
            self._camera_overlay.hide()
            self._set_main_window_visible(True)
            self._set_live_preview(True)
            return

        # Quick health check — don't leave a long “starting” spinner after countdown.
        GLib.timeout_add(
            250,
            self._confirm_recording_started,
            path,
            budget,
            config.include_camera,
            config.include_screen,
            (config.screen_width or screen_size()[0]) if config.include_screen else None,
            teleprompter_enabled,
        )

    def _confirm_recording_started(
        self,
        path: Path,
        budget: dict,
        include_camera: bool,
        include_screen: bool,
        source_width: int | None,
        teleprompter_enabled: bool,
    ) -> bool:
        recorder = self.app.recorder
        if not recorder.is_recording:
            detail = recorder.last_stderr.splitlines()[-1] if recorder.last_stderr else "ffmpeg exited immediately"
            self._emit_log(
                "error",
                "Recording failed to start",
                recorder.last_stderr or detail,
            )
            self._js_busy(None, f"Could not start: {detail}")
            self.app.recorder.close_camera_feed()
            self._close_wayland_capture()
            self._teardown_pulse_mix()
            self._camera_overlay.hide()
            self._set_main_window_visible(True)
            self._set_live_preview(True)
            return False

        self._emit_log(
            "info",
            "Recording confirmed alive",
            f"file={path} budget_s={budget.get('max_seconds')}",
        )
        # Stay hidden while capturing — edge indicator / hotkey stop; window returns on stop.
        self._run_js(
            "window.nexus && window.nexus.recordingStarted("
            f"{json.dumps(str(path))}, {json.dumps(budget)}, {json.dumps(self._calibration_take)}"
            ");"
        )
        self._set_record_preview(True)
        self._indicator.show(started_at=datetime.now())
        if teleprompter_enabled:
            self._teleprompter.show()
        if include_camera and not include_screen:
            self._camera_overlay.set_countdown(None)
            self._camera_overlay.set_preview(str(RECORD_PREVIEW_PATH))
        elif include_camera:
            self._camera_overlay.show(
                str(RECORD_PREVIEW_PATH),
                pip_width=320,
                pip_height=240,
                source_width=source_width,
                crop_picture_in_picture=True,
            )
        return False

    def _stop_recording(self) -> bool:
        self._emit_log("info", "Stop requested")
        self._set_record_preview(False)
        self._camera_overlay.hide()
        self._teleprompter.hide()
        self._close_wayland_capture()
        self.app.recorder.stop()
        return False

    def _on_ffmpeg_stopped(self, code: int, stderr: str) -> None:
        GLib.idle_add(self._finish_stopped, code, stderr)

    def _finish_stopped(self, code: int, stderr: str) -> bool:
        self._set_record_preview(False)
        self._camera_overlay.hide()
        self._teleprompter.hide()
        self._close_wayland_capture()
        self._set_main_window_visible(True)
        self._teardown_pulse_mix()
        path = self.app.recorder.output_path
        size = path.stat().st_size if path is not None and path.exists() else 0
        ok = (
            path is not None
            and path.exists()
            and size > 1024
            and code in (0, 255, -2, -15)
        )
        self._emit_log(
            "info" if ok else "error",
            "ffmpeg exited",
            f"code={code} ok={ok} bytes={size} file={path or '-'}",
        )

        # These are ffmpeg's input-probe log markers, not physical device-arrival
        # timestamps. They diagnose slow initialization only.
        events = self.app.recorder.input_events
        first: dict[str, int] = {}
        for ev in events:
            kind = str(ev.get("kind"))
            ms = int(ev.get("ms", -1))
            if kind not in first:
                first[kind] = ms
            self._emit_log(
                "info",
                f"ffmpeg {kind} probe marker",
                f"+{ms}ms after spawn (initialization marker) · {ev.get('line', '')}",
            )
        if first:
            screen_ms = first.get("screen")
            camera_ms = first.get("camera")
            audio_ms = first.get("audio")
            deltas = []
            if screen_ms is not None and camera_ms is not None:
                deltas.append(f"camera_after_screen={camera_ms - screen_ms}ms")
            if screen_ms is not None and audio_ms is not None:
                deltas.append(f"audio_after_screen={audio_ms - screen_ms}ms")
            if camera_ms is not None and audio_ms is not None:
                deltas.append(f"audio_after_camera={audio_ms - camera_ms}ms")
            self._emit_log(
                "info",
                "Input probe completion deltas",
                (
                    f"first_screen=+{screen_ms}ms first_camera=+{camera_ms}ms "
                    f"first_audio=+{audio_ms}ms"
                    + (f" · {' · '.join(deltas)}" if deltas else "")
                    + " · diagnostics only; not physical A/V latency"
                ),
            )
        else:
            self._emit_log(
                "warn",
                "No screen/camera/audio open markers in ffmpeg stderr",
                "loglevel may be too quiet or devices failed silently",
            )

        if stderr.strip():
            # Prefer lines that mention video sources for picture-sync debugging.
            interesting = [
                ln
                for ln in stderr.strip().splitlines()
                if any(
                    tok in ln.lower()
                    for tok in ("x11grab", "v4l2", "video", "overlay", "pulse", "error", "warning")
                )
            ]
            pick = interesting[-50:] if interesting else stderr.strip().splitlines()[-40:]
            self._emit_log(
                "info" if ok else "error",
                "ffmpeg stderr (video/audio)",
                "\n".join(pick),
            )

        if path is not None and path.exists():
            probe_data = self.app.recorder.probe_file_data(
                path,
                audio_advance_ms=self._active_audio_advance_ms,
                requested_fps=self.app.recorder.requested_video_fps,
            )
            if probe_data.get("error"):
                self._emit_log("warn", "ffprobe stream timing", str(probe_data["error"]))
            else:
                self._emit_log(
                    "info",
                    "ffprobe stream timing",
                    self.app.recorder.format_probe(probe_data),
                )
                lipsync = probe_data.get("lipsync")
                if lipsync:
                    # Container start gap ≈ applied lead is normal; don't WARN on that.
                    residual = probe_data.get("residual_vs_lead_ms")
                    level = "info"
                    if isinstance(residual, (int, float)) and abs(residual) >= 80:
                        level = "warn"
                    self._emit_log(level, "Lip-sync check", lipsync)
                    self._emit_log(
                        "info",
                        "Lip-sync how to read",
                        (
                            f"This take used audio_advance_ms={self._active_audio_advance_ms}. "
                            "ffprobe start times mostly echo that lead — they do not prove "
                            "mid-stream sync. Ears win: picture-then-mic ⇒ increase lead; "
                            "mic-then-picture ⇒ decrease lead."
                        ),
                    )
                duration_check = probe_data.get("duration_check")
                if duration_check:
                    duration_delta = probe_data.get("av_duration_delta_ms")
                    duration_level = "info"
                    if isinstance(duration_delta, (int, float)) and abs(duration_delta) >= 250:
                        duration_level = "warn"
                    self._emit_log(duration_level, "A/V stream duration check", duration_check)
                frame_check = probe_data.get("frame_check")
                if frame_check:
                    delivery = self.app.recorder.last_delivery
                    if delivery:
                        from .background import format_delivery

                        frame_check = f"{frame_check} · {format_delivery(delivery)}"
                    frame_gap = probe_data.get("video_frame_gap")
                    frame_level = "warn" if isinstance(frame_gap, int) and frame_gap >= 2 else "info"
                    self._emit_log(frame_level, "Video frame delivery check", frame_check)

        if ok:
            assert path is not None
            payload = {
                "ok": True,
                "path": str(path),
                "uri": path.resolve().as_uri(),
            }
            self._emit_log("info", "Recording saved", str(path))
            self._set_live_preview(False)
        else:
            detail = stderr.strip().splitlines()[-1] if stderr.strip() else f"exit {code}"
            payload = {
                "ok": False,
                "error": f"Recording failed: {detail}",
                "path": str(path) if path else "",
            }
            self._emit_log(
                "error",
                "Recording failed",
                stderr.strip() or f"ffmpeg exit code {code}",
            )
            self._set_live_preview(True)
        self._indicator.hide()
        self._run_js(f"window.nexus && window.nexus.recordingStopped({json.dumps(payload)});")
        return False
    def _open_path(self, path_str: str | None, *, reveal: bool) -> None:
        if not path_str:
            self._js_status("No recording path to open.")
            return
        path = Path(path_str)
        if not path.exists():
            self._js_status(f"File not found: {path}")
            return

        try:
            if reveal:
                folder = path.parent if path.is_file() else path
                # Prefer selecting the file in the file manager when possible.
                if path.is_file() and shutil.which("nautilus"):
                    subprocess.Popen(
                        ["nautilus", "--select", str(path)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                elif shutil.which("xdg-open"):
                    subprocess.Popen(
                        ["xdg-open", str(folder)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                else:
                    raise RuntimeError("No file manager found (xdg-open / nautilus)")
                self._js_status(f"Opened folder: {folder}")
            else:
                opener = shutil.which("xdg-open") or shutil.which("gio")
                if not opener:
                    raise RuntimeError("No app opener found (xdg-open)")
                cmd = [opener, str(path)] if opener.endswith("xdg-open") else ["gio", "open", str(path)]
                subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self._js_status(f"Opening: {path.name}")
        except Exception as exc:  # noqa: BLE001
            self._emit_log("error", "Could not open path", str(exc))
            self._js_status(f"Could not open: {exc}")

    def _open_fullscreen_player(self, path_str: str | None) -> None:
        """Play a recording fullscreen outside WebKitGTK's crash-prone path."""
        if not path_str:
            self._js_status("No recording selected.")
            return
        path = Path(path_str)
        if not path.is_file():
            self._js_status(f"File not found: {path}")
            return

        candidates = [
            ("mpv", ["--fs", "--force-window=yes", str(path)]),
            ("vlc", ["--fullscreen", str(path)]),
            ("ffplay", ["-fs", "-autoexit", str(path)]),
        ]
        for program, args in candidates:
            executable = shutil.which(program)
            if executable:
                try:
                    subprocess.Popen(
                        [executable, *args],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                    self._js_status(f"Opened fullscreen player: {program}")
                    return
                except OSError:
                    continue
        self._js_status("Install mpv, VLC, or ffplay to use fullscreen playback.")


def main() -> None:
    settings = Gtk.Settings.get_default()
    if settings is not None:
        settings.set_property("gtk-application-prefer-dark-theme", True)
    app = ScreenRecorderApp()
    app.run()
