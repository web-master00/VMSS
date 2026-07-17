#!/usr/bin/env bash
set -euo pipefail

PREFIX="${PREFIX:-/usr/local}"

if [[ "${EUID}" -ne 0 ]]; then
  echo "Re-running with sudo…"
  exec sudo env PREFIX="${PREFIX}" bash "$0" "$@"
fi

rm -rf "${PREFIX}/share/screen-recorder"
rm -f "${PREFIX}/bin/screen-recorder"
rm -f "${PREFIX}/share/pixmaps/vmss.png"
rm -f "${PREFIX}/share/applications/screen-recorder.desktop"
for size in 48 64 128 256 512; do
  rm -f "${PREFIX}/share/icons/hicolor/${size}x${size}/apps/vmss.png"
done

if command -v update-desktop-database >/dev/null; then
  update-desktop-database "${PREFIX}/share/applications" >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null; then
  gtk-update-icon-cache -f "${PREFIX}/share/icons/hicolor" >/dev/null 2>&1 || true
fi

echo "VMSS uninstalled."
