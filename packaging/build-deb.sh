#!/usr/bin/env bash
# Build a double-clickable Ubuntu package. Output: dist/vmss_<version>_all.deb
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="$(python3 -c 'import ast,pathlib; t=pathlib.Path("'"${ROOT}"'/screen_recorder/__init__.py").read_text(); print(ast.parse(t).body[0].value.value)')"
STAGE="$(mktemp -d)"
PKG="${STAGE}/vmss"
APP="${PKG}/usr/share/vmss"
cleanup() { rm -rf "${STAGE}"; }
trap cleanup EXIT

mkdir -p \
  "${APP}" \
  "${PKG}/usr/bin" \
  "${PKG}/usr/share/applications" \
  "${PKG}/usr/share/pixmaps" \
  "${PKG}/DEBIAN"

# Copy the application. Skip caches and tests.
python3 - <<PY
import shutil
from pathlib import Path
src = Path("${ROOT}") / "screen_recorder"
dst = Path("${APP}") / "screen_recorder"
shutil.copytree(
    src,
    dst,
    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.so"),
)
PY

# The blender is built here so an installed copy does not need a compiler.
# Flags stay portable. Do not add an architecture tune or an AVX switch.
gcc -O3 -fPIC -shared \
  -o "${APP}/screen_recorder/native/blend.so" \
  "${APP}/screen_recorder/native/blend.c"

cat > "${PKG}/usr/bin/screen-recorder" <<'EOF'
#!/usr/bin/env python3
import sys
sys.path.insert(0, "/usr/share/vmss")
from screen_recorder.ui import main
if __name__ == "__main__":
    main()
EOF
chmod 755 "${PKG}/usr/bin/screen-recorder"

cat > "${PKG}/usr/share/applications/vmss.desktop" <<'EOF'
[Desktop Entry]
Name=VMSS
Comment=Screen recorder — screen, camera, mic, and system audio
Exec=/usr/bin/screen-recorder
Icon=vmss
Terminal=false
Type=Application
Categories=AudioVideo;Recorder;Utility;
StartupNotify=true
Keywords=record;screen;ffmpeg;capture;vmss;
EOF

ICON="${ROOT}/screen_recorder/web/assets/vmss-logo.png"
install -m 644 "${ICON}" "${PKG}/usr/share/pixmaps/vmss.png"
for size in 48 64 128 256 512; do
  icon_dir="${PKG}/usr/share/icons/hicolor/${size}x${size}/apps"
  mkdir -p "${icon_dir}"
  install -m 644 "${ICON}" "${icon_dir}/vmss.png"
done

cat > "${PKG}/DEBIAN/control" <<EOF
Package: vmss
Version: ${VERSION}
Section: video
Priority: optional
Architecture: all
Maintainer: Armine <armine.simonyan100@gmail.com>
Depends: python3,
 python3-gi,
 python3-gi-cairo,
 python3-opencv,
 gir1.2-gtk-3.0,
 gir1.2-webkit2-4.1 | gir1.2-webkit2-4.0,
 gir1.2-keybinder-3.0,
 gir1.2-gstreamer-1.0,
 ffmpeg,
 v4l-utils,
 x11-utils,
 pulseaudio-utils,
 xdg-desktop-portal,
 xdg-desktop-portal-gtk,
 pipewire,
 pipewire-pulse,
 gstreamer1.0-tools,
 gstreamer1.0-pipewire
Description: Linux screen recorder with camera, audio, and teleprompter
 VMSS records the screen with an optional webcam picture-in-picture,
 microphone, system audio, and a floating teleprompter.
EOF

cat > "${PKG}/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
if [ "$1" = "configure" ]; then
  # Replace a copy previously installed by install.sh.
  rm -rf /usr/local/share/screen-recorder
  rm -f /usr/local/bin/screen-recorder
  rm -f /usr/local/share/pixmaps/vmss.png
  rm -f /usr/local/share/applications/screen-recorder.desktop
  for size in 48 64 128 256 512; do
    rm -f "/usr/local/share/icons/hicolor/${size}x${size}/apps/vmss.png"
  done
  if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database /usr/share/applications >/dev/null 2>&1 || true
  fi
  if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -f /usr/share/icons/hicolor >/dev/null 2>&1 || true
  fi
fi
EOF
chmod 755 "${PKG}/DEBIAN/postinst"

mkdir -p "${ROOT}/dist"
OUT="${ROOT}/dist/vmss_${VERSION}_all.deb"
dpkg-deb --root-owner-group --build "${PKG}" "${OUT}" >/dev/null
# The Update button on 0.1.1 only downloads the 0.1.1 filename.
# Publish the new package under that name too, and under a stable name
# the current updater requests.
cp -f "${OUT}" "${ROOT}/dist/vmss_latest_all.deb"
cp -f "${OUT}" "${ROOT}/dist/vmss_0.1.1_all.deb"
echo "${OUT}"
