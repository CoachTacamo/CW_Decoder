#!/usr/bin/env python3
"""Live CW (Morse code) decoder — captures system audio and decodes in real time.

Usage:
    python live_decode.py [--device INDEX] [--list-devices]

Captures audio from a PulseAudio/PipeWire monitor source (system audio output)
and feeds it through the neural CW decoder model for real-time Morse decoding.

To decode audio from a Web SDR page in your browser:

  1. List devices:  python live_decode.py --list-devices
  2. Run:           python live_decode.py --device 7

  Make sure pavucontrol Recording tab shows this app using
  "Monitor of CW_Capture" as its source.

Setup:
    python3 -m venv venv
    source venv/bin/activate
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install numpy sounddevice

How streaming decode works (frame-sliced sliding window):
    * Keep a rolling window of `chunk` seconds; decode it every `stride` secs.
    * The model outputs one log-prob row per time frame, so frames map
      linearly to time (unlike characters, which bunch up around activity).
    * Each decode emits ONLY the center `stride`-seconds worth of FRAMES —
      text that had full BiLSTM context on both sides.
    * Window k starts at k*stride, so its center slice covers absolute time
      [k*stride + margin, k*stride + margin + stride]. Consecutive slices
      tile perfectly: no duplicates, no gaps.
    * The first decode emits from frame 0 through the end of the center
      slice, and a final flush on shutdown emits the tail.
"""

import argparse
import queue
import sys
import threading
import time

import numpy as np
import sounddevice as sd
import torch

from model import load_model, greedy_decode, SAMPLE_RATE, IDX2CHAR


def bandpass_around_peak(audio, sr=SAMPLE_RATE, lo=300.0, hi=1100.0, bw=150.0):
    """Track the strongest tone in [lo, hi] Hz and bandpass around it.

    Cheap (one FFT round trip) and a big win when there's QRM or broadband
    noise: the model only ever sees a clean slice of spectrum around the
    signal of interest.
    """
    spec = np.fft.rfft(audio)
    freqs = np.fft.rfftfreq(len(audio), 1 / sr)
    band = (freqs > lo) & (freqs < hi)
    if not band.any():
        return audio
    peak = freqs[band][np.argmax(np.abs(spec[band]))]
    mask = np.exp(-0.5 * ((freqs - peak) / bw) ** 2)
    return np.fft.irfft(spec * mask, len(audio)).astype(np.float32)


class LiveDecoder:
    """Captures system audio and decodes CW in real time."""

    def __init__(self, model_path="cw_decoder.pt", device_index=None,
                 chunk_duration=8.0, stride_duration=2.0, torch_device="cpu",
                 use_bandpass=True):
        if not (0 < stride_duration < chunk_duration):
            raise ValueError("stride must be positive and smaller than chunk")

        self.device_index = device_index
        self.chunk_duration = chunk_duration
        self.stride_duration = stride_duration
        self.torch_device = torch_device
        self.use_bandpass = use_bandpass

        # Load model
        print(f"Loading model from {model_path}...")
        self.model = load_model(model_path, device=self.torch_device)
        print(f"Model loaded on {self.torch_device}.")

        # Audio state
        self.audio_queue = queue.Queue()
        self.running = False

        # Ring buffer: sliding window of audio
        self.chunk_samples = int(chunk_duration * SAMPLE_RATE)
        self.stride_samples = int(stride_duration * SAMPLE_RATE)
        self.ring = np.zeros(self.chunk_samples, dtype=np.float32)

        # Emission state
        self.decode_count = 0
        self.total_output = ""

        # Frame-slice geometry: emit the center `stride/chunk` fraction
        self.ratio = self.stride_samples / self.chunk_samples
        self.margin = (1.0 - self.ratio) / 2.0

    # ------------------------------------------------------------ audio --

    def audio_callback(self, indata, frames, time_info, status):
        """Sounddevice callback — buffers incoming audio."""
        if status:
            print(f"\n  [audio: {status}]", file=sys.stderr)
        self.audio_queue.put(indata[:, 0].copy())

    # ----------------------------------------------------------- decode --

    @torch.no_grad()
    def decode_window(self, audio_np):
        """Run the model on one window. Returns (T_frames, classes) log-probs."""
        if self.use_bandpass:
            audio_np = bandpass_around_peak(audio_np)
        x = torch.from_numpy(audio_np).float().unsqueeze(0)
        x = x.to(self.torch_device)
        return self.model(x)[0].cpu()

    def _slice_frames(self, n_frames):
        """Frame indices (f0, f1) bounding the center `stride` of the window."""
        f0 = int(n_frames * self.margin)
        f1 = int(n_frames * (self.margin + self.ratio))
        return f0, f1

    def process_window(self):
        """Decode the current ring and emit the newly-committed slice."""
        logp = self.decode_window(self.ring)
        f0, f1 = self._slice_frames(logp.shape[0])

        if self.decode_count == 0:
            # First full window: emit everything up to the center-slice end,
            # so coverage starts at t=0 with no duplicate and no gap.
            piece = greedy_decode(logp[:f1])
        else:
            piece = greedy_decode(logp[f0:f1])

        self.decode_count += 1
        self._print(piece)

    def flush_tail(self):
        """On shutdown: emit the right margin of the final window, which no
        center slice has covered yet."""
        if self.decode_count == 0:
            # Never had a full window; decode whatever we have, once.
            logp = self.decode_window(self.ring)
            self._print(greedy_decode(logp))
            return
        logp = self.decode_window(self.ring)
        f0, _ = self._slice_frames(logp.shape[0])
        self._print(greedy_decode(logp[f0:]))

    def _print(self, piece):
        if piece:
            print(piece, end="", flush=True)
            self.total_output += piece

    # ------------------------------------------------------------- loop --

    def process_loop(self):
        """Fill the ring, then slide it forward by `stride` per decode."""
        filled = 0
        buffer = np.array([], dtype=np.float32)

        while self.running:
            # Drain audio queue (block briefly so we don't spin)
            try:
                buffer = np.concatenate([buffer,
                                         self.audio_queue.get(timeout=0.1)])
                while True:
                    buffer = np.concatenate([buffer,
                                             self.audio_queue.get_nowait()])
            except queue.Empty:
                pass

            # Phase 1: fill the initial window
            if filled < self.chunk_samples:
                take = min(len(buffer), self.chunk_samples - filled)
                if take > 0:
                    self.ring[filled:filled + take] = buffer[:take]
                    buffer = buffer[take:]
                    filled += take
                if filled >= self.chunk_samples:
                    self.process_window()        # first decode (emits [0, f1])
                continue

            # Phase 2: slide forward one stride at a time
            while len(buffer) >= self.stride_samples:
                s = self.stride_samples
                self.ring[:-s] = self.ring[s:]
                self.ring[-s:] = buffer[:s]
                buffer = buffer[s:]
                self.process_window()            # emits center slice [f0, f1]

    # ------------------------------------------------------------ start --

    def start(self):
        """Start audio capture and decoding."""
        self.running = True

        dev_info = sd.query_devices(self.device_index, kind="input")
        native_rate = int(dev_info["default_samplerate"])

        print(f"Model sample rate: {SAMPLE_RATE} Hz")
        print(f"Device native rate: {native_rate} Hz (will resample)")
        print(f"Window: {self.chunk_duration}s, Stride: {self.stride_duration}s")
        print(f"Bandpass tone tracking: {'on' if self.use_bandpass else 'off'}")
        print(f"Audio device: {self.device_index if self.device_index is not None else 'system default'}")
        print("-" * 60)
        print("Listening for CW... (Ctrl+C to stop)\n")

        proc_thread = threading.Thread(target=self.process_loop, daemon=True)
        proc_thread.start()

        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                device=self.device_index,
                blocksize=int(SAMPLE_RATE * 0.25),   # 250 ms blocks
                callback=self.audio_callback,
            ):
                while self.running:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        except sd.PortAudioError as e:
            print(f"\nAudio error: {e}", file=sys.stderr)
            print("Try --list-devices and pick a valid device.", file=sys.stderr)
        finally:
            self.running = False
            proc_thread.join(timeout=1.0)
            self.flush_tail()
            print("\n\n[Stopped]")
            if self.total_output:
                print(f"\nFull decode:\n{self.total_output}")


def list_audio_devices():
    """Print available audio input devices."""
    print("Available audio input devices:")
    print("-" * 60)
    devices = sd.query_devices()
    found_monitor = False
    for i, dev in enumerate(devices):
        if dev["max_input_channels"] > 0:
            name = dev["name"]
            rate = int(dev["default_samplerate"])
            ch = dev["max_input_channels"]
            is_monitor = "monitor" in name.lower()
            if is_monitor:
                found_monitor = True
            marker = "  <-- MONITOR" if is_monitor else ""
            print(f"  [{i:2d}] {name} ({ch}ch, {rate}Hz){marker}")

    print()
    if found_monitor:
        print("Use a MONITOR device to capture browser/system audio.")
    else:
        print("No monitor auto-detected. Use 'pulse' device (usually index 7)")
        print("and set the source in pavucontrol -> Recording tab to")
        print("'Monitor of CW_Capture' while the script is running.")
    print()
    print("Usage: python live_decode.py --device <INDEX>")


def main():
    parser = argparse.ArgumentParser(
        description="Live CW decoder — real-time Morse decoding from system audio"
    )
    parser.add_argument("--list-devices", action="store_true",
                        help="List audio devices and exit")
    parser.add_argument("--device", type=int, default=None,
                        help="Audio device index")
    parser.add_argument("--model", type=str, default="cw_decoder.pt",
                        help="Path to model weights")
    parser.add_argument("--chunk", type=float, default=8.0,
                        help="Decode window size in seconds (default: 8.0)")
    parser.add_argument("--stride", type=float, default=2.0,
                        help="How often to decode, in seconds (default: 2.0)")
    parser.add_argument("--no-bandpass", action="store_true",
                        help="Disable tone-tracking bandpass pre-filter")
    parser.add_argument("--cuda", action="store_true",
                        help="Use CUDA GPU if available")
    args = parser.parse_args()

    if args.list_devices:
        list_audio_devices()
        return

    torch_device = "cpu"
    if args.cuda:
        if torch.cuda.is_available():
            torch_device = "cuda"
        else:
            print("Warning: CUDA not available, using CPU", file=sys.stderr)

    decoder = LiveDecoder(
        model_path=args.model,
        device_index=args.device,
        chunk_duration=args.chunk,
        stride_duration=args.stride,
        torch_device=torch_device,
        use_bandpass=not args.no_bandpass,
    )
    decoder.start()


if __name__ == "__main__":
    main()