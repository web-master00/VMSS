"""Fullscreen glass-style 3-2-1 countdown before recording starts."""

from __future__ import annotations

from collections.abc import Callable

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, GLib, Gtk, Pango  # noqa: E402


class CountdownOverlay:
    def __init__(self, application: Gtk.Application | None = None) -> None:
        self._application = application
        self._win: Gtk.Window | None = None
        self._fixed: Gtk.Fixed | None = None
        self._glass: Gtk.Widget | None = None
        self._label: Gtk.Label | None = None
        self._tick_id: int | None = None
        self._remaining = 0
        self._on_finished: Callable[[], None] | None = None
        self._on_number: Callable[[str | None], None] | None = None
        self._running = False
        self._geo: Gdk.Rectangle | None = None

    @property
    def is_running(self) -> bool:
        return self._running

    def run(
        self,
        on_finished: Callable[[], None],
        *,
        seconds: int = 3,
        on_number: Callable[[str | None], None] | None = None,
    ) -> None:
        if self._running:
            return
        self._running = True
        self._on_finished = on_finished
        self._on_number = on_number
        self._remaining = max(1, int(seconds))
        self._apply_number(str(self._remaining))
        if on_number is None:
            if self._win is None:
                self._win = self._build()
            self._position_fullscreen()
            self._win.show_all()
            self._win.set_opacity(1.0)
            # After widgets have real sizes, pin the number to the geometric center.
            GLib.idle_add(self._center_glass)
        if self._tick_id is not None:
            GLib.source_remove(self._tick_id)
        self._tick_id = GLib.timeout_add(1000, self._on_tick)

    def cancel(self) -> None:
        self._cleanup(finished=False)

    def destroy(self) -> None:
        self.cancel()
        if self._win is not None:
            if self._application is not None:
                try:
                    self._application.remove_window(self._win)
                except Exception:  # noqa: BLE001
                    pass
            self._win.destroy()
            self._win = None

    def _build(self) -> Gtk.Window:
        # TOPLEVEL + application keeps Gtk.Application alive when the main UI is hidden.
        win = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
        win.set_decorated(False)
        win.set_keep_above(True)
        win.set_skip_taskbar_hint(True)
        win.set_skip_pager_hint(True)
        win.set_accept_focus(False)
        win.set_resizable(False)
        win.set_app_paintable(True)
        win.set_type_hint(Gdk.WindowTypeHint.NOTIFICATION)
        if self._application is not None:
            self._application.add_window(win)

        # Allow true transparency on compositing WMs (Ubuntu/GNOME).
        screen = win.get_screen()
        visual = screen.get_rgba_visual()
        if visual is not None and screen.is_composited():
            win.set_visual(visual)

        css = b"""
        window.countdown-overlay {
          background: rgba(10, 6, 18, 0.28);
        }
        .countdown-glass {
          background: rgba(255, 255, 255, 0.10);
          border: 1px solid rgba(255, 255, 255, 0.22);
          border-radius: 48px;
          padding: 28px 56px;
          box-shadow: 0 24px 80px rgba(0, 0, 0, 0.35);
        }
        .countdown-num {
          color: rgba(255, 255, 255, 0.92);
          font-weight: 700;
          letter-spacing: -0.04em;
          text-shadow: 0 8px 40px rgba(255, 92, 122, 0.45),
                       0 2px 12px rgba(0, 0, 0, 0.35);
        }
        """
        provider = Gtk.CssProvider()
        provider.load_from_data(css)
        Gtk.StyleContext.add_provider_for_screen(
            screen, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
        )
        win.get_style_context().add_class("countdown-overlay")

        # Fixed canvas sized to the monitor; glass is moved to the pixel center.
        fixed = Gtk.Fixed()
        glass = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        glass.set_halign(Gtk.Align.CENTER)
        glass.set_valign(Gtk.Align.CENTER)
        glass.get_style_context().add_class("countdown-glass")

        label = Gtk.Label(label="3")
        label.set_halign(Gtk.Align.CENTER)
        label.set_valign(Gtk.Align.CENTER)
        label.set_justify(Gtk.Justification.CENTER)
        label.get_style_context().add_class("countdown-num")
        label.override_font(Pango.FontDescription("Sans Bold 180"))

        glass.pack_start(label, False, False, 0)
        fixed.put(glass, 0, 0)
        win.add(fixed)

        self._fixed = fixed
        self._glass = glass
        self._label = label
        return win

    def _apply_number(self, text: str) -> None:
        if self._on_number is not None:
            self._on_number(text)
        if self._label is not None:
            self._label.set_text(text)
        # Digit width changes (3 vs 1 vs ●) — re-center after text update.
        GLib.idle_add(self._center_glass)

    def _position_fullscreen(self) -> None:
        assert self._win is not None
        display = self._win.get_display()
        monitor = display.get_primary_monitor()
        if monitor is None:
            monitor = display.get_monitor(0)
        geo = monitor.get_geometry()
        self._geo = geo
        # Explicit geometry — avoid fullscreen() which can confuse some WMs / apps.
        self._win.set_size_request(geo.width, geo.height)
        self._win.resize(geo.width, geo.height)
        self._win.move(geo.x, geo.y)
        if self._fixed is not None:
            self._fixed.set_size_request(geo.width, geo.height)

    def _center_glass(self) -> bool:
        if self._win is None or self._fixed is None or self._glass is None or self._geo is None:
            return False
        alloc = self._fixed.get_allocation()
        width = alloc.width if alloc.width > 1 else self._geo.width
        height = alloc.height if alloc.height > 1 else self._geo.height

        self._glass.show_all()
        min_sz, nat_sz = self._glass.get_preferred_size()
        gw = max(nat_sz.width, min_sz.width, 1)
        gh = max(nat_sz.height, min_sz.height, 1)

        x = max(0, (width - gw) // 2)
        y = max(0, (height - gh) // 2)
        self._fixed.move(self._glass, x, y)
        return False

    def _on_tick(self) -> bool:
        self._remaining -= 1
        if self._remaining > 0:
            self._apply_number(str(self._remaining))
            return True
        # Brief "go" beat, then finish.
        self._apply_number("●")
        GLib.timeout_add(280, self._finish)
        self._tick_id = None
        return False

    def _finish(self) -> bool:
        callback = self._on_finished
        self._cleanup(finished=True)
        if callback is not None:
            callback()
        return False

    def _cleanup(self, *, finished: bool) -> None:
        if self._tick_id is not None:
            GLib.source_remove(self._tick_id)
            self._tick_id = None
        if self._on_number is not None:
            self._on_number(None)
            self._on_number = None
        if self._win is not None:
            self._win.hide()
        self._running = False
        self._on_finished = None
