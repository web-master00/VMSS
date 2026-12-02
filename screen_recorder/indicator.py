"""Always-on-top recording indicator on the right screen edge."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import Gdk, GdkPixbuf, GLib, Gtk, Pango  # noqa: E402


class RecordIndicator:
    def __init__(self, on_click: Callable[[], None] | None = None) -> None:
        self._on_click = on_click
        self._win: Gtk.Window | None = None
        self._pulse_id: int | None = None
        self._tick_id: int | None = None
        self._opacity = 1.0
        self._dir = -1
        self._started_at: datetime | None = None
        self._dot: Gtk.Widget | None = None
        self._time_label: Gtk.Label | None = None

    def show(self, started_at: datetime | None = None) -> None:
        self._started_at = started_at or datetime.now()
        if self._win is None:
            self._win = self._build()
        self._refresh_time()
        self._position()
        self._win.show_all()
        self._win.set_opacity(1.0)
        self._opacity = 1.0
        self._dir = -1
        if self._pulse_id is None:
            self._pulse_id = GLib.timeout_add(70, self._pulse)
        if self._tick_id is None:
            self._tick_id = GLib.timeout_add(1000, self._on_tick)

    def lift(self) -> None:
        """Keep the stop control above a full-screen camera view."""
        if self._win is None or not self._win.get_visible():
            return
        self._win.set_keep_above(True)
        window = self._win.get_window()
        if window is not None:
            window.raise_()

    def hide(self) -> None:
        if self._pulse_id is not None:
            GLib.source_remove(self._pulse_id)
            self._pulse_id = None
        if self._tick_id is not None:
            GLib.source_remove(self._tick_id)
            self._tick_id = None
        self._started_at = None
        if self._win is not None:
            self._win.hide()

    def destroy(self) -> None:
        self.hide()
        if self._win is not None:
            self._win.destroy()
            self._win = None

    def _build(self) -> Gtk.Window:
        win = Gtk.Window(type=Gtk.WindowType.POPUP)
        win.set_decorated(False)
        win.set_keep_above(True)
        win.set_skip_taskbar_hint(True)
        win.set_skip_pager_hint(True)
        win.set_accept_focus(False)
        win.set_resizable(False)
        win.set_default_size(72, 64)
        win.set_app_paintable(True)
        win.set_tooltip_text("Click to stop recording")

        win.set_events(
            win.get_events()
            | Gdk.EventMask.BUTTON_PRESS_MASK
            | Gdk.EventMask.ENTER_NOTIFY_MASK
            | Gdk.EventMask.LEAVE_NOTIFY_MASK
        )
        win.connect("button-press-event", self._on_button_press)
        win.connect("enter-notify-event", self._on_enter)
        win.connect("leave-notify-event", self._on_leave)

        css = b"""
        window.rec-indicator {
          background: rgba(12, 8, 18, 0.78);
          border-radius: 16px;
          border: 1px solid rgba(255, 92, 122, 0.5);
        }
        .rec-dot {
          background: #ff4466;
          border-radius: 50%;
          min-width: 12px;
          min-height: 12px;
          margin: 10px 8px 4px 8px;
          box-shadow: 0 0 12px #ff4466;
        }
        .rec-time {
          color: #ffe4ea;
          font-size: 11px;
          font-weight: 600;
          letter-spacing: 0.04em;
          margin: 0 8px 10px 8px;
        }
        """
        provider = Gtk.CssProvider()
        provider.load_from_data(css)
        screen = Gdk.Screen.get_default()
        Gtk.StyleContext.add_provider_for_screen(
            screen, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
        )
        win.get_style_context().add_class("rec-indicator")

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        box.set_halign(Gtk.Align.CENTER)
        box.set_valign(Gtk.Align.CENTER)

        dot = Gtk.Box()
        dot.set_size_request(12, 12)
        dot.set_halign(Gtk.Align.CENTER)
        dot.get_style_context().add_class("rec-dot")
        box.pack_start(dot, False, False, 0)

        label = Gtk.Label(label="--:--:--")
        label.set_halign(Gtk.Align.CENTER)
        label.get_style_context().add_class("rec-time")
        label.set_ellipsize(Pango.EllipsizeMode.END)
        box.pack_start(label, False, False, 0)

        win.add(box)
        self._dot = dot
        self._time_label = label
        return win

    def _on_button_press(self, _widget: Gtk.Widget, event: Gdk.EventButton) -> bool:
        if event.type != Gdk.EventType.BUTTON_PRESS or event.button != 1:
            return False
        if self._on_click is not None:
            self._on_click()
            return True
        return False

    def _on_enter(self, win: Gtk.Widget, _event: Gdk.EventCrossing) -> bool:
        gdk_win = win.get_window()
        if gdk_win is not None:
            cursor = Gdk.Cursor.new_from_name(win.get_display(), "pointer")
            gdk_win.set_cursor(cursor)
        return False

    def _on_leave(self, win: Gtk.Widget, _event: Gdk.EventCrossing) -> bool:
        gdk_win = win.get_window()
        if gdk_win is not None:
            gdk_win.set_cursor(None)
        return False

    def _refresh_time(self) -> None:
        if self._time_label is None or self._started_at is None:
            return
        elapsed = max(0, int((datetime.now() - self._started_at).total_seconds()))
        hours, remainder = divmod(elapsed, 3600)
        minutes, seconds = divmod(remainder, 60)
        self._time_label.set_text(f"{hours:02d}:{minutes:02d}:{seconds:02d}")

    def _on_tick(self) -> bool:
        if self._win is None or not self._win.get_visible():
            return False
        self._refresh_time()
        return True

    def _position(self) -> None:
        assert self._win is not None
        display = self._win.get_display()
        monitor = display.get_primary_monitor()
        if monitor is None:
            monitor = display.get_monitor(0)
        geo = monitor.get_geometry()
        w = 76
        h = 64
        self._win.resize(w, h)
        x = geo.x + geo.width - w - 6
        y = geo.y + geo.height // 2 - h // 2
        self._win.move(x, y)

    def _pulse(self) -> bool:
        if self._win is None or not self._win.get_visible():
            return False
        self._opacity += self._dir * 0.09
        if self._opacity <= 0.35:
            self._opacity = 0.35
            self._dir = 1
        elif self._opacity >= 1.0:
            self._opacity = 1.0
            self._dir = -1
        self._win.set_opacity(self._opacity)
        return True


class RecordingCameraOverlay:
    """Live self-view while recording.

    With the screen in the take, this is a small tile in the bottom-right.
    A camera-only take fills the screen with you.
    """

    def __init__(self) -> None:
        self._win: Gtk.Window | None = None
        self._image: Gtk.Image | None = None
        self._preview_path = None
        self._tick_id: int | None = None
        self._pip_width = 320
        self._pip_height = 240
        self._margin = 24
        self._source_width: int | None = None
        self._crop_picture_in_picture = True
        self._full_size: tuple[int, int] | None = None

    def show(
        self,
        preview_path: str,
        *,
        pip_width: int = 320,
        pip_height: int = 240,
        source_width: int | None = None,
        crop_picture_in_picture: bool = True,
    ) -> None:
        self._preview_path = preview_path
        self._pip_width = pip_width
        self._pip_height = pip_height
        self._source_width = source_width
        self._crop_picture_in_picture = crop_picture_in_picture
        if self._win is None:
            self._win = self._build()
        self._apply_layout()
        self._win.show_all()
        if not self._crop_picture_in_picture:
            self._win.fullscreen()
        if self._tick_id is None:
            self._tick_id = GLib.timeout_add(200, self._refresh)
        self._refresh()

    def hide(self) -> None:
        if self._tick_id is not None:
            GLib.source_remove(self._tick_id)
            self._tick_id = None
        if self._win is not None:
            self._win.unfullscreen()
            self._win.hide()

    def destroy(self) -> None:
        self.hide()
        if self._win is not None:
            self._win.destroy()
            self._win = None

    def _build(self) -> Gtk.Window:
        win = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
        win.set_decorated(False)
        win.set_keep_above(True)
        win.set_skip_taskbar_hint(True)
        win.set_skip_pager_hint(True)
        win.set_accept_focus(False)
        win.set_resizable(True)
        win.set_default_size(242, 182)
        win.set_app_paintable(True)
        win.set_tooltip_text("Drag to move your live camera view")
        win.set_events(win.get_events() | Gdk.EventMask.BUTTON_PRESS_MASK)
        win.connect("button-press-event", self._on_drag_start)

        css = b"""
        window.rec-camera-overlay {
          background: rgba(12, 8, 18, 0.84);
          border-radius: 14px;
          border: 1px solid rgba(255, 255, 255, 0.32);
          box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45);
        }
        window.rec-camera-full {
          background: #000;
          border-radius: 0;
          border: none;
          box-shadow: none;
        }
        image.rec-camera-image {
          border-radius: 12px;
          margin: 1px;
        }
        window.rec-camera-full image.rec-camera-image {
          border-radius: 0;
          margin: 0;
        }
        """
        provider = Gtk.CssProvider()
        provider.load_from_data(css)
        screen = Gdk.Screen.get_default()
        Gtk.StyleContext.add_provider_for_screen(
            screen, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
        )
        win.get_style_context().add_class("rec-camera-overlay")

        image = Gtk.Image()
        image.set_size_request(240, 180)
        image.set_halign(Gtk.Align.CENTER)
        image.set_valign(Gtk.Align.CENTER)
        image.get_style_context().add_class("rec-camera-image")
        win.add(image)
        self._image = image
        return win

    @staticmethod
    def _on_drag_start(win: Gtk.Window, event: Gdk.EventButton) -> bool:
        if event.type == Gdk.EventType.BUTTON_PRESS and event.button == 1:
            if "rec-camera-full" in win.get_style_context().list_classes():
                return False
            win.begin_move_drag(event.button, int(event.x_root), int(event.y_root), event.time)
            return True
        return False

    def _apply_layout(self) -> None:
        assert self._win is not None and self._image is not None
        style = self._win.get_style_context()
        if self._crop_picture_in_picture:
            style.remove_class("rec-camera-full")
            self._full_size = None
            self._win.unfullscreen()
            self._image.set_size_request(240, 180)
            self._win.set_tooltip_text("Drag to move your live camera view")
            self._position()
            return
        style.add_class("rec-camera-full")
        display = self._win.get_display()
        monitor = display.get_primary_monitor() or display.get_monitor(0)
        geo = monitor.get_geometry()
        self._full_size = (geo.width, geo.height)
        self._image.set_size_request(geo.width, geo.height)
        self._win.set_tooltip_text("You fill the screen in this recording")
        self._win.move(geo.x, geo.y)
        self._win.resize(geo.width, geo.height)

    def _cover(self, pixbuf: GdkPixbuf.Pixbuf, width: int, height: int) -> GdkPixbuf.Pixbuf:
        scale = max(width / pixbuf.get_width(), height / pixbuf.get_height())
        scaled_w = max(1, round(pixbuf.get_width() * scale))
        scaled_h = max(1, round(pixbuf.get_height() * scale))
        scaled = pixbuf.scale_simple(scaled_w, scaled_h, GdkPixbuf.InterpType.BILINEAR)
        if scaled is None:
            return pixbuf
        crop_x = max(0, (scaled_w - width) // 2)
        crop_y = max(0, (scaled_h - height) // 2)
        crop_w = min(width, scaled.get_width() - crop_x)
        crop_h = min(height, scaled.get_height() - crop_y)
        return scaled.new_subpixbuf(crop_x, crop_y, crop_w, crop_h)

    def _refresh(self) -> bool:
        if self._win is None or not self._win.get_visible() or self._image is None:
            return False
        if not self._preview_path:
            return True
        try:
            pixbuf = GdkPixbuf.Pixbuf.new_from_file(self._preview_path)
            if self._crop_picture_in_picture and self._source_width:
                scale = pixbuf.get_width() / self._source_width
                pip_width = max(1, round(self._pip_width * scale))
                pip_height = max(1, round(self._pip_height * scale))
                margin = max(0, round(self._margin * scale))
                x = max(0, pixbuf.get_width() - pip_width - margin)
                y = max(0, pixbuf.get_height() - pip_height - margin)
                width = min(pip_width, pixbuf.get_width() - x)
                height = min(pip_height, pixbuf.get_height() - y)
                crop = pixbuf.new_subpixbuf(x, y, width, height)
            else:
                crop = pixbuf
            if self._full_size is not None:
                scaled = self._cover(crop, self._full_size[0], self._full_size[1])
            else:
                scaled = crop.scale_simple(240, 180, GdkPixbuf.InterpType.BILINEAR)
            if scaled is not None:
                self._image.set_from_pixbuf(scaled)
        except (GLib.Error, OSError):
            # ffmpeg may be replacing the JPEG at the instant it is read.
            pass
        return True

    def _position(self) -> None:
        assert self._win is not None
        display = self._win.get_display()
        monitor = display.get_primary_monitor() or display.get_monitor(0)
        geo = monitor.get_geometry()
        width, height = 242, 182
        self._win.resize(width, height)
        self._win.move(geo.x + geo.width - width - 16, geo.y + geo.height - height - 16)
