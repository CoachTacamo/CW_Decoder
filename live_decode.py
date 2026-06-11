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
"""

import argparse
import sys
import threading
import queue
import time

import numpy as np
import sounddevice as sd
import torch

from model import load_model, greedy_decode, SAMPLE_RATE, IDX2CHAR


class LiveDecoder:
    """Captures system audio and decodes CW in real time."""

    def __init__(self, model_path="cw_decoder_fully_trained.pt", device_index=None,
                 chunk_duration=8.0, stride_duration=2.0, torch_device="cpu"):
        self.device_index = device_index
        self.chunk_duration = chunk_duration
        self.stride_duration = stride_duration
        self.torch_device = torch_device

        # Load model
        print(f"Loading model from {model_path}...")
        self.model = load_model(model_path, device=self.torch_device)
        print(f"Model loaded on {self.torch_device}.")

        # Audio state
        self.audio_queue = queue.Queue()
        self.running = False

        # Ring buffer: keep a sliding window of audio
        self.chunk_samples = int(chunk_duration * SAMPLE_RATE)
        self.stride_samples = int(stride_duration * SAMPLE_RATE)

        # Deduplication
        self.last_text = ""
        self.total_output = ""
        self.decode_count = 0

    def audio_callback(self, indata, frames, time_info, status):
        """Sounddevice callback — buffers incoming audio."""
        if status:
            print(f"\n  [audio: {status}]", file=sys.stderr)
        self.audio_queue.put(indata[:, 0].copy())

    @torch.no_grad()
    def decode_chunk(self, audio_np):
        """Run model on a chunk of audio, return decoded text."""
        audio_tensor = torch.from_numpy(audio_np).float().unsqueeze(0)
        audio_tensor = audio_tensor.to(self.torch_device)
        log_probs = self.model(audio_tensor)  # (1, T, 43)
        text = greedy_decode(log_probs[0])
        return text

    def process_loop(self):
        """Sliding window decode: keep a full chunk, advance by stride."""
        # Accumulate audio until we have a full chunk
        ring = np.zeros(self.chunk_samples, dtype=np.float32)
        filled = 0  # how many samples we've actually received total
        next_decode_at = self.chunk_samples  # decode after first full window

        buffer = np.array([], dtype=np.float32)

        while self.running:
            # Drain audio queue
            try:
                while True:
                    chunk = self.audio_queue.get(timeout=0.1)
                    buffer = np.concatenate([buffer, chunk])
            except queue.Empty:
                pass

            # Feed buffer into the ring
            while len(buffer) >= self.stride_samples or (filled < self.chunk_samples and len(buffer) > 0):
                if filled < self.chunk_samples:
                    # Still filling the initial window
                    take = min(len(buffer), self.chunk_samples - filled)
                    ring[filled:filled + take] = buffer[:take]
                    buffer = buffer[take:]
                    filled += take
                else:
                    # Slide the window forward by stride
                    take = min(len(buffer), self.stride_samples)
                    if take < self.stride_samples:
                        break  # wait for more data
                    # Shift ring left by stride_samples, append new data
                    ring[:self.chunk_samples - self.stride_samples] = ring[self.stride_samples:]
                    ring[self.chunk_samples - self.stride_samples:self.chunk_samples - self.stride_samples + take] = buffer[:take]
                    buffer = buffer[take:]
                    filled += take

                    # Decode the full window
                    text = self.decode_chunk(ring)
                    self._emit(text)

            # Decode once we first fill the window
            if filled >= self.chunk_samples and not self.last_text:
                text = self.decode_chunk(ring)
                self._emit(text)

    def _emit(self, text):
        """Emit the center slice of decoded text corresponding to the stride.

        With a sliding window, the new stride of audio lands at the right edge.
        But in terms of the full decode, that audio's BEST decoding is when it
        sits in the center of a later window. To balance latency and accuracy,
        we emit from the center of the current window — this text has good
        BiLSTM context on both sides.

        To avoid duplicates: we track how many center-slices we've emitted and
        only emit the next one.
        """
        if not text:
            return

        total_chars = len(text)
        ratio = self.stride_duration / self.chunk_duration

        # The center slice: skip (1-ratio)/2 from each edge
        margin = (1.0 - ratio) / 2.0
        start = int(total_chars * margin)
        end = int(total_chars * (1.0 - margin))
        center_text = text[start:end]

        if self.decode_count == 0:
            # First decode — emit everything
            print(text, end="", flush=True)
            self.total_output += text
        else:
            # Subsequent decodes — emit only the center slice
            if center_text:
                print(center_text, end="", flush=True)
                self.total_output += center_text

        self.last_text = text
        self.decode_count += 1

    def start(self):
        """Start audio capture and decoding."""
        self.running = True

        # Query the actual device sample rate
        dev_info = sd.query_devices(self.device_index, kind='input')
        native_rate = int(dev_info['default_samplerate'])

        print(f"Model sample rate: {SAMPLE_RATE} Hz")
        print(f"Device native rate: {native_rate} Hz (will resample)")
        print(f"Window: {self.chunk_duration}s, Stride: {self.stride_duration}s")
        print(f"Audio device: {self.device_index or 'system default'}")
        print("-" * 60)
        print("Listening for CW... (Ctrl+C to stop)\n")

        # Start processing thread
        proc_thread = threading.Thread(target=self.process_loop, daemon=True)
        proc_thread.start()

        # Capture at the model's expected sample rate.
        # sounddevice/PipeWire will resample from native rate.
        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                device=self.device_index,
                blocksize=int(SAMPLE_RATE * 0.25),  # 250ms blocks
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
    parser.add_argument("--model", type=str, default="cw_decoder_fully_trained.pt",
                        help="Path to model weights")
    parser.add_argument("--chunk", type=float, default=8.0,
                        help="Decode window size in seconds (default: 8.0)")
    parser.add_argument("--stride", type=float, default=2.0,
                        help="How often to decode, in seconds (default: 2.0)")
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
    )
    decoder.start()


if __name__ == "__main__":
    main()
