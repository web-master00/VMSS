"""A floating, auto-scrolling teleprompter used while recording."""

from __future__ import annotations

from html import escape
from html.parser import HTMLParser

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, GLib, Gtk, Pango  # noqa: E402


class _MarkupConverter(HTMLParser):
    """Convert the safe, useful subset of pasted HTML to Pango markup."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.plain_parts: list[str] = []
        self._tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attrs_dict = dict(attrs)
        if tag in {"p", "div", "li"}:
            self._newline()
            self._tags.append("")
        elif tag == "br":
            self.parts.append("\n")
            self.plain_parts.append("\n")
        elif tag in {"b", "strong"}:
            self.parts.append("<b>")
            self._tags.append("</b>")
        elif tag in {"i", "em"}:
            self.parts.append("<i>")
            self._tags.append("</i>")
        elif tag == "u":
            self.parts.append("<u>")
            self._tags.append("</u>")
        elif tag in {"span", "font"}:
            color = attrs_dict.get("color") or self._style_color(attrs_dict.get("style", ""))
            if color:
                self.parts.append(f'<span foreground="{escape(color, quote=True)}">')
                self._tags.append("</span>")
            else:
                self._tags.append("")
        else:
            self._tags.append("")

    def handle_endtag(self, _tag: str) -> None:
        if self._tags:
            closing = self._tags.pop()
            if closing:
                self.parts.append(closing)

    def handle_data(self, data: str) -> None:
        self.parts.append(escape(data))
        self.plain_parts.append(data)

    def _newline(self) -> None:
        if self.parts and not self.parts[-1].endswith("\n"):
            self.parts.append("\n")
        if self.plain_parts and not self.plain_parts[-1].endswith("\n"):
            self.plain_parts.append("\n")

    @staticmethod
    def _style_color(style: str) -> str | None:
        for declaration in style.split(";"):
            key, _, value = declaration.partition(":")
            if key.strip().lower() == "color" and value.strip():
                return value.strip()
        return None

    def markup(self) -> str:
        while self._tags:
            closing = self._tags.pop()
            if closing:
                self.parts.append(closing)
        return "".join(self.parts).strip()

    def plain_text(self) -> str:
        return "".join(self.plain_parts).strip()


class TeleprompterOverlay:
    """A user-visible native overlay, masked from the captured output."""

    _WIDTH = 600
    _HEIGHT = 520
    _TOP_MARGIN = 80

    def __init__(self) -> None:
        self._win: Gtk.Window | None = None
        self._scroll: Gtk.ScrolledWindow | None = None
        self._label: Gtk.Label | None = None
        self._speed = 42
        self._timer_id: int | None = None
        self._auto_scroll = True
        self._hovered = False
        self._maximized = False
        self._mask_rect: tuple[int, int, int, int] | None = None

    def prepare(self, html: str, speed: int | float) -> bool:
        """Render the supplied formatted text and position the hidden window."""
        markup = _MarkupConverter()
        markup.feed(html or "")
        text = markup.markup()
        if not text:
            self.hide()
            self._mask_rect = None
            return False

        try:
            numeric_speed = int(speed)
        except (TypeError, ValueError):
            numeric_speed = 42
        self._speed = max(5, min(240, numeric_speed))
        if self._win is None:
            self._win = self._build()
        assert self._scroll is not None and self._label is not None
        label = self._label
        try:
            label.set_markup(text)
        except GLib.Error:
            # Clipboard HTML can carry color syntax that Pango does not accept.
            # Keep the script usable rather than preventing the recording.
            label.set_text(markup.plain_text())
        self._position_initial()
        self._auto_scroll = True
        self._hovered = False
        adjustment = self._scroll.get_vadjustment()
        adjustment.set_value(adjustment.get_lower())
        return True

    @property
    def mask_rect(self) -> tuple[int, int, int, int] | None:
        return self._mask_rect

    def show(self, *, auto_scroll: bool = True) -> None:
        if self._win is None:
            return
        self._win.show_all()
        self._auto_scroll = auto_scroll
        if self._timer_id is None:
            self._timer_id = GLib.timeout_add(30, self._tick)

    def lift(self) -> None:
        """Keep the script above a full-screen camera view."""
        if self._win is None or not self._win.get_visible():
            return
        self._win.set_keep_above(True)
        window = self._win.get_window()
        if window is not None:
            window.raise_()

    def hide(self) -> None:
        if self._timer_id is not None:
            GLib.source_remove(self._timer_id)
            self._timer_id = None
        if self._win is not None:
            self._win.hide()
        self._hovered = False

    def destroy(self) -> None:
        self.hide()
        if self._win is not None:
            self._win.destroy()
            self._win = None

    def _build(self) -> Gtk.Window:
        win = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
        win.set_decorated(False)
        win.set_keep_above(True)
        win.set_skip_taskbar_hint(False)
        win.set_skip_pager_hint(True)
        win.set_resizable(True)
        win.set_app_paintable(True)
        win.set_type_hint(Gdk.WindowTypeHint.NORMAL)
        win.set_default_size(self._WIDTH, self._HEIGHT)
        win.set_size_request(self._WIDTH, self._HEIGHT)

        screen = win.get_screen()
        visual = screen.get_rgba_visual()
        if visual is not None and screen.is_composited():
            win.set_visual(visual)

        css = b"""
        window.teleprompter-overlay {
          background: transparent;
        }
        .teleprompter-card {
          background-color: rgba(0, 0, 0, 0.78);
          border: 1px solid rgba(255, 255, 255, 0.18);
          border-radius: 16px;
          box-shadow: 0 20px 60px rgba(0, 0, 0, 0.45);
        }
        .teleprompter-title {
          color: rgba(244, 240, 250, 0.68);
          font-size: 12px;
          font-weight: 700;
          padding: 9px 12px;
        }
        .teleprompter-control {
          min-width: 26px;
          min-height: 26px;
          margin: 5px 4px;
          padding: 0;
          border-radius: 8px;
          color: #f4f0fa;
          background: rgba(255, 255, 255, 0.10);
          border: 1px solid rgba(255, 255, 255, 0.16);
        }
        .teleprompter-text {
          color: #f4f0fa;
          font-size: 24px;
          padding: 16px 26px 28px;
        }
        """
        provider = Gtk.CssProvider()
        provider.load_from_data(css)
        Gtk.StyleContext.add_provider_for_screen(
            screen, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
        )
        win.get_style_context().add_class("teleprompter-overlay")
        win.add_events(Gdk.EventMask.ENTER_NOTIFY_MASK | Gdk.EventMask.LEAVE_NOTIFY_MASK)
        win.connect("enter-notify-event", self._on_pointer_enter)
        win.connect("leave-notify-event", self._on_pointer_leave)

        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        root.get_style_context().add_class("teleprompter-card")
        header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        header.set_events(header.get_events() | Gdk.EventMask.BUTTON_PRESS_MASK)
        header.connect("button-press-event", self._begin_drag)
        title = Gtk.Label(label="Teleprompter · scrolling stops when you scroll")
        title.set_halign(Gtk.Align.START)
        title.set_hexpand(True)
        title.get_style_context().add_class("teleprompter-title")
        header.pack_start(title, True, True, 0)

        minimize = Gtk.Button(label="—")
        minimize.set_tooltip_text("Minimize teleprompter")
        minimize.get_style_context().add_class("teleprompter-control")
        minimize.connect("clicked", lambda *_: win.iconify())
        header.pack_start(minimize, False, False, 0)
        maximize = Gtk.Button(label="□")
        maximize.set_tooltip_text("Maximize or restore teleprompter")
        maximize.get_style_context().add_class("teleprompter-control")
        maximize.connect("clicked", self._toggle_maximize)
        header.pack_start(maximize, False, False, 0)
        close = Gtk.Button(label="×")
        close.set_tooltip_text("Close teleprompter")
        close.get_style_context().add_class("teleprompter-control")
        close.connect("clicked", lambda *_: self.hide())
        header.pack_start(close, False, False, 0)
        root.pack_start(header, False, False, 0)

        scroll = Gtk.ScrolledWindow()
        scroll.set_size_request(-1, 380)
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_overlay_scrolling(True)
        scroll.set_events(scroll.get_events() | Gdk.EventMask.SCROLL_MASK)
        scroll.connect("scroll-event", self._stop_for_manual_scroll)
        label = Gtk.Label()
        label.set_halign(Gtk.Align.FILL)
        label.set_valign(Gtk.Align.START)
        label.set_xalign(0)
        label.set_line_wrap(True)
        label.set_line_wrap_mode(Pango.WrapMode.WORD_CHAR)
        label.set_selectable(True)
        label.set_size_request(self._WIDTH - 34, -1)
        label.get_style_context().add_class("teleprompter-text")
        scroll.add(label)
        root.pack_start(scroll, True, True, 0)

        win.add(root)
        self._scroll = scroll
        self._label = label
        return win

    def _position_initial(self) -> None:
        assert self._win is not None
        display = self._win.get_display()
        monitor = display.get_primary_monitor() or display.get_monitor(0)
        geo = monitor.get_geometry()
        x = geo.x + max(0, (geo.width - self._WIDTH) // 2)
        y = geo.y + self._TOP_MARGIN
        self._win.resize(self._WIDTH, self._HEIGHT)
        self._win.move(x, y)
        self._mask_rect = (x, y, self._WIDTH, self._HEIGHT)

    def _begin_drag(self, widget: Gtk.Widget, event: Gdk.EventButton) -> bool:
        if event.button != 1 or self._win is None:
            return False
        self._win.begin_move_drag(event.button, int(event.x_root), int(event.y_root), event.time)
        return True

    def _toggle_maximize(self, _button: Gtk.Button) -> None:
        if self._win is None:
            return
        if self._maximized:
            self._win.unmaximize()
        else:
            self._win.maximize()
        self._maximized = not self._maximized

    def _stop_for_manual_scroll(self, *_args: object) -> bool:
        # Scrolling up after the script has reached the bottom re-enables the
        # timer. It remains paused while the pointer is still hovering.
        self._auto_scroll = True
        return False

    def _on_pointer_enter(self, *_args: object) -> bool:
        self._hovered = True
        return False

    def _on_pointer_leave(self, *_args: object) -> bool:
        self._hovered = False
        return False

    def _tick(self) -> bool:
        if self._win is None or not self._win.get_visible() or self._scroll is None:
            return False
        if not self._auto_scroll or self._hovered:
            return True
        adjustment = self._scroll.get_vadjustment()
        maximum = max(adjustment.get_lower(), adjustment.get_upper() - adjustment.get_page_size())
        next_value = min(maximum, adjustment.get_value() + self._speed * 0.03)
        adjustment.set_value(next_value)
        if next_value >= maximum:
            self._auto_scroll = False
        return True
