"""Native XDG ScreenCast portal and PipeWire capture for Wayland sessions."""

from __future__ import annotations

import os
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import gi

gi.require_version("Gio", "2.0")
gi.require_version("GLib", "2.0")
from gi.repository import Gio, GLib  # noqa: E402


_PORTAL_BUS = "org.freedesktop.portal.Desktop"
_PORTAL_PATH = "/org/freedesktop/portal/desktop"
_SCREENCAST = "org.freedesktop.portal.ScreenCast"
_REQUEST = "org.freedesktop.portal.Request"
_RESPONSE_TIMEOUT_S = 45
_SOURCE_MONITOR = 1
_SOURCE_WINDOW = 2
_CURSOR_EMBEDDED = 2


class WaylandCaptureError(RuntimeError):
    """The portal or PipeWire capture path could not be initialized."""


@dataclass(frozen=True)
class WaylandSource:
    """Authorized PipeWire stream details returned by the portal."""

    node_id: int
    width: int
    height: int


class WaylandCapture:
    """Capture an authorized portal stream as BGRA frames via GStreamer."""

    def __init__(self) -> None:
        self._bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        self._session_handle: str | None = None
        self._remote_fd: int | None = None
        self._source: WaylandSource | None = None
        self._gst: Any = None
        self._pipeline: Any = None
        self._sink: Any = None
        self._frame_callback: Callable[[bytes], None] | None = None
        self._first_frame = threading.Event()
        self._lock = threading.Lock()
        self._closed = False

    @property
    def source(self) -> WaylandSource:
        if self._source is None:
            raise WaylandCaptureError("Wayland source has not been selected")
        return self._source

    @classmethod
    def select_source(cls) -> "WaylandCapture":
        """Show the compositor picker and start a PipeWire stream."""
        if not os.environ.get("WAYLAND_DISPLAY"):
            raise WaylandCaptureError("No Wayland display is available")
        capture = cls()
        try:
            capture._open_portal_session()
            capture._start_pipewire()
            return capture
        except Exception:
            capture.close()
            raise

    def set_frame_callback(self, callback: Callable[[bytes], None] | None) -> None:
        """Set the sink called from GStreamer's streaming thread for each frame."""
        with self._lock:
            self._frame_callback = callback

    def close(self) -> None:
        """Release PipeWire, GStreamer, and the portal session."""
        if self._closed:
            return
        self._closed = True
        with self._lock:
            self._frame_callback = None
        if self._pipeline is not None:
            try:
                self._pipeline.set_state(self._gst.State.NULL)
            except Exception:  # noqa: BLE001
                pass
            self._pipeline = None
            self._sink = None
        if self._session_handle:
            try:
                self._bus.call_sync(
                    _PORTAL_BUS,
                    self._session_handle,
                    "org.freedesktop.portal.Session",
                    "Close",
                    None,
                    None,
                    Gio.DBusCallFlags.NONE,
                    -1,
                    None,
                )
            except GLib.Error:
                pass
            self._session_handle = None
        if self._remote_fd is not None:
            try:
                os.close(self._remote_fd)
            except OSError:
                pass
            self._remote_fd = None

    def _open_portal_session(self) -> None:
        create = self._portal_request(
            "CreateSession",
            GLib.Variant("(a{sv})", (self._options(handle_token=True),)),
        )
        session = self._unpack(create.get("session_handle"))
        if not isinstance(session, str):
            raise WaylandCaptureError("The portal did not return a ScreenCast session")
        self._session_handle = session

        self._portal_request(
            "SelectSources",
            GLib.Variant(
                "(oa{sv})",
                (
                    session,
                    self._options(
                        handle_token=True,
                        types=_SOURCE_MONITOR | _SOURCE_WINDOW,
                        multiple=False,
                        cursor_mode=_CURSOR_EMBEDDED,
                    ),
                ),
            ),
        )
        started = self._portal_request(
            "Start",
            GLib.Variant(
                "(osa{sv})",
                (session, "", self._options(handle_token=True)),
            ),
        )
        streams = self._unpack(started.get("streams"))
        if not isinstance(streams, (list, tuple)) or not streams:
            raise WaylandCaptureError("The portal did not return a screen stream")
        node_id, properties = streams[0]
        width, height = self._stream_size(properties)
        self._source = WaylandSource(int(node_id), width, height)
        self._remote_fd = self._open_pipewire_remote(session)

    def _portal_request(self, method: str, parameters: GLib.Variant) -> dict[str, Any]:
        try:
            result = self._bus.call_sync(
                _PORTAL_BUS,
                _PORTAL_PATH,
                _SCREENCAST,
                method,
                parameters,
                GLib.VariantType.new("(o)"),
                Gio.DBusCallFlags.NONE,
                -1,
                None,
            )
        except GLib.Error as exc:
            raise WaylandCaptureError(f"ScreenCast portal {method} failed: {exc.message}") from exc
        handle = result.unpack()[0]
        response = self._wait_for_response(handle)
        if response is None:
            raise WaylandCaptureError(f"ScreenCast portal {method} timed out")
        code, values = response
        if code != 0:
            raise WaylandCaptureError("Screen source selection was cancelled")
        return values

    def _wait_for_response(self, handle: str) -> tuple[int, dict[str, Any]] | None:
        loop = GLib.MainLoop()
        response: tuple[int, dict[str, Any]] | None = None

        def on_response(
            _connection: Gio.DBusConnection,
            _sender_name: str,
            _object_path: str,
            _interface_name: str,
            _signal_name: str,
            parameters: GLib.Variant,
            _user_data: object,
        ) -> None:
            nonlocal response
            code, values = parameters.unpack()
            response = int(code), dict(values)
            loop.quit()

        subscription = self._bus.signal_subscribe(
            _PORTAL_BUS,
            _REQUEST,
            "Response",
            handle,
            None,
            Gio.DBusSignalFlags.NONE,
            on_response,
            None,
        )

        def on_timeout() -> bool:
            loop.quit()
            return False

        timeout = GLib.timeout_add_seconds(_RESPONSE_TIMEOUT_S, on_timeout)
        loop.run()
        self._bus.signal_unsubscribe(subscription)
        if response is not None:
            GLib.source_remove(timeout)
        return response

    def _open_pipewire_remote(self, session: str) -> int:
        try:
            result, fd_list = self._bus.call_with_unix_fd_list_sync(
                _PORTAL_BUS,
                _PORTAL_PATH,
                _SCREENCAST,
                "OpenPipeWireRemote",
                GLib.Variant("(oa{sv})", (session, {})),
                GLib.VariantType.new("(h)"),
                Gio.DBusCallFlags.NONE,
                -1,
                None,
                None,
            )
            fd_index = int(result.unpack()[0])
            return fd_list.get(fd_index)
        except GLib.Error as exc:
            raise WaylandCaptureError(f"Could not open the PipeWire stream: {exc.message}") from exc

    @staticmethod
    def _options(
        *,
        handle_token: bool = False,
        types: int | None = None,
        multiple: bool | None = None,
        cursor_mode: int | None = None,
    ) -> dict[str, GLib.Variant]:
        values: dict[str, GLib.Variant] = {}
        if handle_token:
            values["handle_token"] = GLib.Variant("s", f"vmss{uuid.uuid4().hex}")
        if types is not None:
            values["types"] = GLib.Variant("u", types)
        if multiple is not None:
            values["multiple"] = GLib.Variant("b", multiple)
        if cursor_mode is not None:
            values["cursor_mode"] = GLib.Variant("u", cursor_mode)
        return values

    @staticmethod
    def _stream_size(properties: Any) -> tuple[int, int]:
        properties = WaylandCapture._unpack(properties)
        if isinstance(properties, dict):
            size = WaylandCapture._unpack(properties.get("size"))
            if isinstance(size, (list, tuple)) and len(size) >= 2:
                try:
                    return max(1, int(size[0])), max(1, int(size[1]))
                except (TypeError, ValueError):
                    pass
        # The appsink will correct these from negotiated caps before recording.
        return 1920, 1080

    @staticmethod
    def _unpack(value: Any) -> Any:
        return value.unpack() if isinstance(value, GLib.Variant) else value

    def _start_pipewire(self) -> None:
        try:
            gi.require_version("Gst", "1.0")
            from gi.repository import Gst
        except (ValueError, ImportError) as exc:
            raise WaylandCaptureError(
                "GStreamer PipeWire support is unavailable. Install gstreamer1.0-pipewire "
                "and gir1.2-gstreamer-1.0."
            ) from exc
        Gst.init(None)
        self._gst = Gst
        source = self.source
        pipeline_description = (
            f"pipewiresrc fd={self._remote_fd} path={source.node_id} do-timestamp=true "
            "! videoconvert ! video/x-raw,format=BGRA "
            "! appsink name=vmss_sink emit-signals=true max-buffers=2 drop=true sync=false"
        )
        try:
            self._pipeline = Gst.parse_launch(pipeline_description)
        except GLib.Error as exc:
            raise WaylandCaptureError(f"Could not create PipeWire capture pipeline: {exc.message}") from exc
        self._sink = self._pipeline.get_by_name("vmss_sink")
        if self._sink is None:
            raise WaylandCaptureError("Could not initialize the PipeWire video sink")
        self._sink.connect("new-sample", self._on_new_sample)
        if self._pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            raise WaylandCaptureError("Could not start the PipeWire capture pipeline")
        if not self._first_frame.wait(timeout=8):
            raise WaylandCaptureError("Timed out waiting for frames from the selected source")

    def _on_new_sample(self, sink: Any) -> Any:
        sample = sink.emit("pull-sample")
        if sample is None:
            return self._gst.FlowReturn.ERROR
        caps = sample.get_caps()
        structure = caps.get_structure(0) if caps is not None else None
        if structure is not None:
            width = structure.get_value("width")
            height = structure.get_value("height")
            if isinstance(width, int) and isinstance(height, int) and self._source is not None:
                self._source = WaylandSource(self._source.node_id, width, height)
        buffer = sample.get_buffer()
        success, map_info = buffer.map(self._gst.MapFlags.READ)
        if not success:
            return self._gst.FlowReturn.ERROR
        try:
            frame = bytes(map_info.data)
        finally:
            buffer.unmap(map_info)
        self._first_frame.set()
        with self._lock:
            callback = self._frame_callback
        if callback is not None and not self._closed:
            try:
                callback(frame)
            except (BrokenPipeError, OSError):
                pass
        return self._gst.FlowReturn.OK
