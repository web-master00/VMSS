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

Run the installer again after changing the project:

```bash
cd "/home/armine/Desktop/Screen Recorder" && bash install.sh
```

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
