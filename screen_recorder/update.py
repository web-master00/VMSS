"""Download the latest VMSS from GitHub and reinstall it over the system copy."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

REPO_URL = "https://github.com/web-master00/VMSS.git"
CACHE_DIR = Path.home() / ".cache" / "vmss" / "src"


def git_commands(cache: Path, *, has_checkout: bool) -> list[list[str]]:
    if has_checkout:
        return [
            ["git", "-C", str(cache), "fetch", "origin"],
            ["git", "-C", str(cache), "checkout", "main"],
            ["git", "-C", str(cache), "reset", "--hard", "origin/main"],
        ]
    cache.parent.mkdir(parents=True, exist_ok=True)
    return [["git", "clone", "--branch", "main", REPO_URL, str(cache)]]


def privilege_command(script: Path) -> list[str]:
    """Run install.sh as root. pkexec shows Ubuntu's graphical password dialog."""
    if os.geteuid() == 0:
        return ["bash", str(script)]
    if shutil.which("pkexec"):
        return ["pkexec", "bash", str(script)]
    return ["sudo", "bash", str(script)]


def update_from_github(cache: Path = CACHE_DIR) -> None:
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("Git is required to update. Install it with: sudo apt install git")
    commands = git_commands(cache, has_checkout=(cache / ".git").is_dir())
    for command in commands:
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "git failed").strip()
            raise RuntimeError(detail)
    script = cache / "install.sh"
    if not script.is_file():
        raise RuntimeError("The downloaded update does not include install.sh.")
    result = subprocess.run(privilege_command(script), check=False, capture_output=True, text=True)
    if result.returncode != 0:
        if result.returncode in (126, 127):
            raise RuntimeError("Update cancelled.")
        detail = (result.stderr or result.stdout or "install failed").strip()
        raise RuntimeError(detail.splitlines()[-1] if detail else "install failed")


def relaunch_installed_app() -> None:
    executable = shutil.which("screen-recorder") or "/usr/local/bin/screen-recorder"
    subprocess.Popen(
        [executable],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
