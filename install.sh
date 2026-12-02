#!/usr/bin/env bash
# Install Screen Recorder system-wide (X11 and Wayland, Ubuntu).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="${PREFIX:-/usr/local}"
APP_DIR="${PREFIX}/share/screen-recorder"
BIN_DIR="${PREFIX}/bin"
DESKTOP_DIR="${PREFIX}/share/applications"

if [[ "${EUID}" -ne 0 ]]; then
  echo "Re-running with sudo…"
  exec sudo env PREFIX="${PREFIX}" bash "$0" "$@"
fi

pkg_available() {
  local candidate
  candidate="$(apt-cache policy "$1" 2>/dev/null | awk '/Candidate:/ {print $2; exit}')"
  [[ -n "$candidate" && "$candidate" != "(none)" ]]
}
if pkg_available gir1.2-webkit2-4.1; then
  WEBKIT_PKG=gir1.2-webkit2-4.1
elif pkg_available gir1.2-webkit2-4.0; then
  WEBKIT_PKG=gir1.2-webkit2-4.0
else
  echo "No WebKitGTK package found (gir1.2-webkit2-4.1 or gir1.2-webkit2-4.0)." >&2
  exit 1
fi
echo "Installing dependencies (ffmpeg, GTK, ${WEBKIT_PKG}, Wayland portal)…"
apt-get update -qq
apt-get install -y \
  ffmpeg python3-gi python3-gi-cairo python3-opencv \
  gir1.2-gtk-3.0 "${WEBKIT_PKG}" gir1.2-keybinder-3.0 gir1.2-gstreamer-1.0 \
  v4l-utils x11-utils pulseaudio-utils \
  xdg-desktop-portal xdg-desktop-portal-gtk \
  pipewire pipewire-pulse gstreamer1.0-tools gstreamer1.0-pipewire

echo "Installing app to ${APP_DIR}…"
rm -rf "${APP_DIR}"
mkdir -p "${APP_DIR}" "${BIN_DIR}" "${DESKTOP_DIR}"
cp -a "${ROOT}/screen_recorder" "${APP_DIR}/"
install -m 755 "${ROOT}/bin/screen-recorder" "${BIN_DIR}/screen-recorder"

# Make the launcher find the package regardless of PREFIX.
cat > "${BIN_DIR}/screen-recorder" <<EOF
#!/usr/bin/env python3
import sys
sys.path.insert(0, "${APP_DIR}")
from screen_recorder.ui import main
if __name__ == "__main__":
    main()
EOF
chmod 755 "${BIN_DIR}/screen-recorder"

install -m 644 "${ROOT}/packaging/screen-recorder.desktop" "${DESKTOP_DIR}/screen-recorder.desktop"
install -m 644 "${ROOT}/screen_recorder/web/assets/vmss-logo.png" "${APP_DIR}/vmss-logo.png"

# Ubuntu/GNOME picks up icons from hicolor + pixmaps.
ICON_SRC="${ROOT}/screen_recorder/web/assets/vmss-logo.png"
mkdir -p "${PREFIX}/share/pixmaps"
install -m 644 "${ICON_SRC}" "${PREFIX}/share/pixmaps/vmss.png"
for size in 48 64 128 256 512; do
  icon_dir="${PREFIX}/share/icons/hicolor/${size}x${size}/apps"
  mkdir -p "${icon_dir}"
  install -m 644 "${ICON_SRC}" "${icon_dir}/vmss.png"
done

# Point Exec at absolute path so the menu entry always works.
sed -i "s|^Exec=.*|Exec=${BIN_DIR}/screen-recorder|" "${DESKTOP_DIR}/screen-recorder.desktop"
sed -i "s|^Icon=.*|Icon=vmss|" "${DESKTOP_DIR}/screen-recorder.desktop"
sed -i "s|^Name=.*|Name=VMSS|" "${DESKTOP_DIR}/screen-recorder.desktop"

# The .deb and this script install to different folders and both name the
# menu entry VMSS. Remove the one we did not just write so only one remains.
if [[ "${PREFIX}" == "/usr/local" ]]; then
  if dpkg -s vmss >/dev/null 2>&1; then
    apt-get remove -y vmss
  fi
  rm -rf /usr/share/vmss
  rm -f /usr/bin/screen-recorder
  rm -f /usr/share/applications/vmss.desktop
  rm -f /usr/share/pixmaps/vmss.png
else
  rm -rf /usr/local/share/screen-recorder
  rm -f /usr/local/bin/screen-recorder
  rm -f /usr/local/share/applications/screen-recorder.desktop
  rm -f /usr/local/share/pixmaps/vmss.png
fi
for size in 48 64 128 256 512; do
  if [[ "${PREFIX}" == "/usr/local" ]]; then
    rm -f "/usr/share/icons/hicolor/${size}x${size}/apps/vmss.png"
  else
    rm -f "/usr/local/share/icons/hicolor/${size}x${size}/apps/vmss.png"
  fi
done

if command -v update-desktop-database >/dev/null; then
  update-desktop-database /usr/share/applications >/dev/null 2>&1 || true
  update-desktop-database /usr/local/share/applications >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null; then
  gtk-update-icon-cache -f /usr/share/icons/hicolor >/dev/null 2>&1 || true
  gtk-update-icon-cache -f "${PREFIX}/share/icons/hicolor" >/dev/null 2>&1 || true
fi

echo
echo "Installed."
echo "  Launch from the app menu: VMSS"
echo "  Or run: screen-recorder"
echo
echo "Uninstall: sudo ${ROOT}/uninstall.sh"
