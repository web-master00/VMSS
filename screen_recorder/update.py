"""Download the latest VMSS package and install it.

The file is a normal Ubuntu package. Installing it opens the system password
window. Git and a terminal are not required.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

# One stable file. The app used to ask for vmss_<its own version>_all.deb,
# so an already-installed copy never looked for a newer package.
DEB_NAME = "vmss_latest_all.deb"
DEB_URL = f"https://github.com/web-master00/VMSS/raw/main/dist/{DEB_NAME}"
CACHE_DIR = Path.home() / ".cache" / "vmss"
_DOWNLOAD_ERROR = "Could not download the update. Check the internet connection and try again."


def fetch_package(destination: Path, url: str = DEB_URL) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "VMSS"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".deb.part")
            temporary.write_bytes(response.read())
            temporary.replace(destination)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(_DOWNLOAD_ERROR) from exc


def privilege_command(*args: str) -> list[str]:
    """Run a command as root. pkexec shows Ubuntu's graphical password dialog."""
    command = list(args)
    if os.geteuid() == 0:
        return command
    if shutil.which("pkexec"):
        return ["pkexec", *command]
    return ["sudo", *command]


def update_from_github(cache: Path = CACHE_DIR) -> None:
    package = cache / DEB_NAME
    fetch_package(package)
    result = subprocess.run(
        privilege_command("apt-get", "install", "--reinstall", "-y", str(package)),
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        if result.returncode in (126, 127):
            raise RuntimeError("Update cancelled.")
        detail = (result.stderr or result.stdout or "install failed").strip()
        raise RuntimeError(detail.splitlines()[-1] if detail else "install failed")


def relaunch_installed_app() -> None:
    executable = shutil.which("screen-recorder") or "/usr/bin/screen-recorder"
    subprocess.Popen(
        [executable],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
