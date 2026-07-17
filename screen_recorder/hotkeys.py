"""Global hotkey binding via libkeybinder (X11)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

HOTKEY = "<Ctrl><Shift>R"
HOTKEY_LABEL = "Ctrl + Shift + R"


def bind_toggle_hotkey(callback: Callable[[], None]) -> bool:
    """Bind the global record toggle hotkey. Returns True on success."""
    try:
        import gi

        gi.require_version("Keybinder", "3.0")
        from gi.repository import Keybinder
    except (ValueError, ImportError) as exc:
        print(f"Keybinder unavailable: {exc}")
        return False

    Keybinder.init()

    def _handler(_keystring: str, _data: Any) -> None:
        callback()

    # Unbind first in case of re-init.
    try:
        Keybinder.unbind(HOTKEY)
    except Exception:
        pass

    return bool(Keybinder.bind(HOTKEY, _handler, None))


def unbind_toggle_hotkey() -> None:
    try:
        import gi

        gi.require_version("Keybinder", "3.0")
        from gi.repository import Keybinder

        Keybinder.unbind(HOTKEY)
    except Exception:
        pass
