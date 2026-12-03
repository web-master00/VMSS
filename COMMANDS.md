# VMSS useful commands

Run these commands from a terminal. Commands that refer to the project assume it is located at:

```bash
cd "/home/armine/Desktop/Screen Recorder"
```

## Run during development

```bash
python3 -m screen_recorder
```

## Install as an Ubuntu application

Installs required packages, the `screen-recorder` command, and the **VMSS** app-menu launcher:

```bash
cd "/home/armine/Desktop/Screen Recorder" && bash install.sh
```

After installation:

```bash
screen-recorder
```

## Update an existing installation

Open VMSS, stop any recording, and press **Update**. Approve the password window. VMSS installs `vmss_latest_all.deb` from the project and restarts. The window title should then read **VMSS 0.1.13**, and the first log line should contain `version=0.1.13`.

The same package can be installed by hand:

```bash
curl -L -o /tmp/vmss_latest_all.deb https://github.com/web-master00/VMSS/raw/main/dist/vmss_latest_all.deb
sudo apt-get install --reinstall -y /tmp/vmss_latest_all.deb
dpkg-query -W -f 'installed ${Package} ${Version}\n' vmss
```

A compiler is not required. The portable blender is already inside the package.

## Uninstall

```bash
cd "/home/armine/Desktop/Screen Recorder" && bash uninstall.sh
```

## View the VMSS diagnostic log

```bash
less ~/.local/share/vmss/vmss.log
```

Follow new log entries live:

```bash
tail -f ~/.local/share/vmss/vmss.log
```

After updating to 0.1.13, record a camera clip with a background and then check:

- `VMSS started` contains `version=0.1.13`.
- `Portable blender loaded` appears. `Portable blender is unavailable` means the OpenCV fallback is in use.
- `Background cut measured` appears before `Recording started`.
- `Background timing` lines list `written_fps`, `pace`, `capture_dropped`, and `encode_replaced`. On a take that is not waiting out a startup stall, `pace` stays near a few milliseconds.
- `Video frame delivery check` names `requested_fps` separately from `stored_fps`.

The four-frame camera buffer in this release has not been confirmed on a physical webcam. A saved file near 15 fps, with `pace` of only a few milliseconds, means the writer fix is in place and the camera open still needs that hardware check.

Copy the whole file when sending a report:

```bash
cp ~/.local/share/vmss/vmss.log ~/Videos/vmss-0.1.13.log
```

## Check the current desktop session

VMSS supports both X11/Xorg and Wayland sessions:

```bash
echo "$XDG_SESSION_TYPE"
```

Expected output is either:

```text
x11
# or
wayland
```

## Verify Wayland capture prerequisites

On Wayland, VMSS opens your desktop’s standard screen/window picker before the
countdown. The picker determines whether window capture is available; some
compositors offer monitor capture only.

```bash
systemctl --user status xdg-desktop-portal --no-pager
systemctl --user status pipewire --no-pager
gst-inspect-1.0 pipewiresrc
```

If a command is missing or inactive, reinstall the application dependencies:

```bash
cd "/home/armine/Desktop/Screen Recorder" && bash install.sh
```

For KDE, GNOME, and other desktops, keep that desktop’s own
`xdg-desktop-portal` backend installed. VMSS uses the backend selected by the
desktop rather than forcing a separate compositor integration.

## Check FFmpeg

```bash
ffmpeg -version
```

## List webcams

```bash
v4l2-ctl --list-devices
```

## List PulseAudio/PipeWire audio sources

```bash
pactl list short sources
```

## Reset saved audio-sync calibrations

This removes all saved VMSS audio-sync offsets:

```bash
rm -f ~/.local/share/vmss/sync-calibrations.json
```

## Open the recordings folder

```bash
xdg-open "$HOME/Videos/Screen Recorder"
```
