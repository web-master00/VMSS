"""List and delete saved recordings."""

from __future__ import annotations

from pathlib import Path


def list_recordings(output_dir: str | Path) -> list[dict]:
    folder = Path(output_dir).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    for path in folder.glob("*.mp4"):
        try:
            st = path.stat()
        except OSError:
            continue
        items.append(
            {
                "path": str(path.resolve()),
                "name": path.name,
                "size": st.st_size,
                "size_label": _format_bytes(st.st_size),
                "mtime": int(st.st_mtime),
                "mtime_label": _format_mtime(st.st_mtime),
                "uri": path.resolve().as_uri(),
            }
        )
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return items


def delete_recording(path_str: str, output_dir: str | Path) -> None:
    """Delete a recording only if it lives under the output folder."""
    folder = Path(output_dir).expanduser().resolve()
    path = Path(path_str).expanduser().resolve()
    if folder not in path.parents and path.parent != folder:
        raise RuntimeError("Refusing to delete a file outside the recordings folder")
    if path.suffix.lower() != ".mp4":
        raise RuntimeError("Only MP4 recordings can be deleted")
    if not path.is_file():
        raise RuntimeError("Recording not found")
    path.unlink()


def delete_all_recordings(output_dir: str | Path) -> list[str]:
    """Delete every MP4 recording directly inside the output folder."""
    folder = Path(output_dir).expanduser().resolve()
    deleted: list[str] = []
    for item in list_recordings(folder):
        delete_recording(item["path"], folder)
        deleted.append(item["path"])
    return deleted


def _format_bytes(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            if unit in ("B", "KB"):
                return f"{int(size)} {unit}"
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"


def _format_mtime(ts: float) -> str:
    from datetime import datetime

    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
