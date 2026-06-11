# Audio Setup Guide — CW Decoder

How to route browser audio (Web SDR) through the CW decoder on a PipeWire/PulseAudio Linux system.

## Prerequisites

```bash
sudo apt install pulseaudio-utils pavucontrol
```

## Step 1: Create a Virtual Sink

Create a null sink that acts as a capture point for browser audio:

```bash
pactl load-module module-null-sink sink_name=cw_capture sink_properties=device.description=CW_Capture
```

This creates an output device called "CW_Capture" that doesn't play to any speakers — it just holds audio for capture.

## Step 2: Route Browser Audio to the Sink

Open pavucontrol:

```bash
pavucontrol &
```

1. Go to the **Playback** tab
2. Find your browser (Chromium, Firefox, etc.)
3. Change its output to **CW_Capture**

## Step 3: (Optional) Listen While Decoding

To hear the audio at the same time, add a loopback from the capture sink to your speakers:

```bash
pactl load-module module-loopback source=cw_capture.monitor sink=@DEFAULT_SINK@
```

## Step 4: Test Audio Is Flowing

Activate the virtual environment and run the test script:

```bash
source venv/bin/activate
python test_audio.py --device 7
```

While the test is running, open pavucontrol → **Recording** tab and set the Python app's source to **"Monitor of CW_Capture"**.

You should see level bars in the terminal. If you see `Peak amplitude: 0.000000`, the source isn't set correctly in pavucontrol.

## Step 5: Run the Decoder

```bash
python live_decode.py --device 7
```

Again, check pavucontrol → Recording tab and make sure it's reading from **"Monitor of CW_Capture"**.

Decoded CW text will stream to your terminal. Press Ctrl+C to stop.

## Cleanup

Remove the loopback and null sink when done:

```bash
pactl unload-module module-loopback
pactl unload-module module-null-sink
```

Or just log out/reboot — loaded modules don't persist by default.

## Making It Persistent (Optional)

To auto-load the null sink on boot, add to `~/.config/pulse/default.pa` or `/etc/pulse/default.pa`:

```
load-module module-null-sink sink_name=cw_capture sink_properties=device.description=CW_Capture
```

## Troubleshooting

| Problem | Fix |
|---------|-----|
| No monitor in device list | Run `pactl load-module module-null-sink ...` first |
| Test shows 0.0 amplitude | Switch source in pavucontrol Recording tab |
| Decoder runs but no output | Confirm audio is playing in browser and routed to CW_Capture |
| `pactl: command not found` | `sudo apt install pulseaudio-utils` |
| Device index changed | Re-run `python live_decode.py --list-devices` |
