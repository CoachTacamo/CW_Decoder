#!/usr/bin/env python3
"""Live CW (Morse code) decoder v2 — robust streaming with time-aligned commits.

Usage:
    python live_decode.py [--device INDEX] [--list-devices]
    python live_decode.py --wav recording.wav          # offline diagnosis mode
    python live_decode.py --device 7 --save-audio session.wav

Key design points (v2):

  NORMALIZATION — every analysis window is scaled to peak ~0.9 before the
  model sees it, exactly matching how the training data was prepared. The
  model's log-spectrogram front-end is not amplitude-invariant, so feeding
  it quiet system audio silently costs accuracy. A gain floor prevents
  pure-noise windows from being amplified into hallucinations.

  TIME-ALIGNED COMMITS — instead of emitting a fixed center slice of text,
  every decoded character carries a timestamp (from its CTC spike frame).
  A character is committed exactly once, by the window where it falls
  inside the commit interval. Commit boundaries are SNAPPED TO SILENCE
  (the most blank-dominant frame near the nominal cut) and the exact
  boundary is carried to the next window — so characters can never be
  duplicated or lost at a boundary, at any sending speed.

  DIAGNOSIS MODE — `--wav file.wav` decodes a recording two ways: one
  full-context pass (the model's best possible output) and the streaming
  path (what live mode would print). If they differ, the streaming logic
  is at fault; if both are wrong, it's the model — no more guessing.

  RECORDING — `--save-audio out.wav` writes everything heard to disk:
  instant fine-tuning corpus + reproducible bug reports.
"""

import argparse
import queue
import sys
import threading
import time
import wave

import numpy as np
import sounddevice as sd
import torch

from model import load_model, SAMPLE_RATE, IDX2CHAR

BLANK = 0  # CTC blank class index


# --------------------------------------------------------------- helpers --

def bandpass_around_peak(audio, sr=SAMPLE_RATE, lo=300.0, hi=1100.0, bw=150.0):
    """Find the strongest tone in [lo, hi] Hz and bandpass around it."""
    spec = np.fft.rfft(audio)
    freqs = np.fft.rfftfreq(len(audio), 1 / sr)
    band = (freqs > lo) & (freqs < hi)
    if not band.any():
        return audio
    peak = freqs[band][np.argmax(np.abs(spec[band]))]
    mask = np.exp(-0.5 * ((freqs - peak) / bw) ** 2)
    return np.fft.irfft(spec * mask, len(audio)).astype(np.float32)


def normalize(audio, target_peak=0.9, gain_floor=0.05):
    """Scale to the training amplitude. gain_floor caps the boost applied to
    near-silent windows so noise isn't amplified into hallucinations."""
    peak = float(np.max(np.abs(audio)))
    return (audio * (target_peak / max(peak, gain_floor))).astype(np.float32)


def condition(audio, use_bandpass=True, bw=150.0, gain_floor=0.05):
    """The full pre-model chain: bandpass, then normalize."""
    if use_bandpass:
        audio = bandpass_around_peak(audio, bw=bw)
    return normalize(audio, gain_floor=gain_floor)


# ------------------------------------------------------------- assembler --

class StreamAssembler:
    """Turns overlapping window decodes into one duplicate-free transcript.

    Every CTC emission has a frame index -> absolute timestamp. We maintain
    a moving absolute boundary `commit_from`; each window commits the events
    in [commit_from, commit_to), where commit_to is `right_margin` seconds
    before the window's end (so committed characters always had right-hand
    context), SNAPPED to the most blank-dominant frame within +/- `snap`
    seconds (so the cut lands in silence, never inside a character).
    The boundary carries over exactly, so the intervals partition time.
    """

    def __init__(self, chunk_s, stride_s, right_margin_s=2.0, snap_s=0.3,
                 idx2char=None):
        if right_margin_s >= chunk_s:
            raise ValueError("right_margin must be smaller than chunk")
        self.chunk_s = chunk_s
        self.stride_s = stride_s
        self.right_margin_s = right_margin_s
        self.snap_s = snap_s
        self.idx2char = idx2char or IDX2CHAR
        self.commit_from = 0.0     # absolute seconds: everything before is final
        self.n_windows = 0

    @staticmethod
    def _events(logp):
        """Greedy CTC path -> [(frame, class_id)] for non-blank emissions."""
        ids = logp.argmax(-1)
        events, prev = [], BLANK
        for f, i in enumerate(ids):
            i = int(i)
            if i != prev and i != BLANK:
                events.append((f, i))
            prev = i
        return events

    def push(self, logp, window_start_s=None):
        """Feed one window's (T, classes) log-probs. Returns newly final text."""
        logp = np.asarray(logp)
        T = logp.shape[0]
        fps = T / self.chunk_s
        w0 = (self.n_windows * self.stride_s
              if window_start_s is None else window_start_s)
        self.n_windows += 1

        # Choose the commit cut: nominal point, snapped to the CENTER of the
        # longest silent (blank-decoded) run nearby — maximally far from any
        # character spike, so per-window timing jitter can't flip a character
        # across the cut.
        f_nom = int((self.chunk_s - self.right_margin_s) * fps)
        d = max(1, int(self.snap_s * fps))
        lo, hi = max(0, f_nom - d), min(T - 1, f_nom + d)
        ids = logp[lo:hi + 1].argmax(-1)
        f_cut, best_len, run_start = f_nom, 0, None
        for j, is_blank in enumerate(ids == BLANK):
            if is_blank:
                if run_start is None:
                    run_start = j
                run_len = j - run_start + 1
                if run_len > best_len:
                    best_len = run_len
                    f_cut = lo + run_start + run_len // 2
            else:
                run_start = None
        commit_to = w0 + f_cut / fps

        out = []
        for f, i in self._events(logp):
            t = w0 + f / fps
            if self.commit_from <= t < commit_to:
                out.append(self.idx2char.get(i, ""))
        if commit_to > self.commit_from:
            self.commit_from = commit_to
        return "".join(out)

    def flush(self, logp, window_start_s=None):
        """Final window at shutdown: commit everything not yet committed.

        window_start_s: absolute start time of THIS window. Defaults to the
        last pushed window's position (correct when re-decoding the same
        ring at shutdown); pass it explicitly when the final window is a
        new, never-pushed position (as in wav offline mode).
        """
        logp = np.asarray(logp)
        T = logp.shape[0]
        fps = T / self.chunk_s
        w0 = (max(0, self.n_windows - 1) * self.stride_s
              if window_start_s is None else window_start_s)
        out = []
        for f, i in self._events(logp):
            t = w0 + f / fps
            if t >= self.commit_from:
                out.append(self.idx2char.get(i, ""))
        self.commit_from = w0 + self.chunk_s
        return "".join(out)


# ------------------------------------------------------------- decoders --

def greedy_text(logp, idx2char=IDX2CHAR):
    """Plain greedy CTC decode of a full (T, classes) array to text."""
    out, prev = [], BLANK
    for i in np.asarray(logp).argmax(-1):
        i = int(i)
        if i != prev and i != BLANK:
            out.append(idx2char.get(i, ""))
        prev = i
    return "".join(out)


class LiveDecoder:
    """Captures system audio and decodes CW in real time."""

    def __init__(self, model_path="cw_decoder.pt", device_index=None,
                 chunk_duration=8.0, stride_duration=3.0, torch_device="cpu",
                 use_bandpass=True, bw=150.0, gain_floor=0.05,
                 right_margin=2.0, save_audio=None, debug=False):
        if not (0 < stride_duration < chunk_duration):
            raise ValueError("stride must be positive and smaller than chunk")

        self.device_index = device_index
        self.chunk_duration = chunk_duration
        self.stride_duration = stride_duration
        self.torch_device = torch_device
        self.use_bandpass = use_bandpass
        self.bw = bw
        self.gain_floor = gain_floor
        self.save_audio = save_audio
        self.debug = debug

        print(f"Loading model from {model_path}...")
        self.model = load_model(model_path, device=self.torch_device)
        print(f"Model loaded on {self.torch_device}.")

        self.audio_queue = queue.Queue()
        self.running = False

        self.chunk_samples = int(chunk_duration * SAMPLE_RATE)
        self.stride_samples = int(stride_duration * SAMPLE_RATE)
        self.ring = np.zeros(self.chunk_samples, dtype=np.float32)

        self.assembler = StreamAssembler(chunk_duration, stride_duration,
                                         right_margin_s=right_margin)
        self.total_output = ""
        self.recorded = [] if save_audio else None

    # ------------------------------------------------------------ audio --

    def audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"\n  [audio: {status}]", file=sys.stderr)
        mono = indata[:, 0].copy()
        self.audio_queue.put(mono)
        if self.recorded is not None:
            self.recorded.append(mono)

    # ----------------------------------------------------------- decode --

    @torch.no_grad()
    def decode_window(self, audio_np):
        audio_np = condition(audio_np, self.use_bandpass, self.bw,
                             self.gain_floor)
        x = torch.from_numpy(audio_np).float().unsqueeze(0)
        x = x.to(self.torch_device)
        return self.model(x)[0].cpu().numpy()

    def process_window(self):
        logp = self.decode_window(self.ring)
        piece = self.assembler.push(logp)
        if self.debug:
            rms = float(np.sqrt(np.mean(self.ring ** 2)))
            print(f"\n  [win {self.assembler.n_windows}: rms={rms:.4f} "
                  f"raw='{greedy_text(logp)}' commit='{piece}']",
                  file=sys.stderr)
        self._print(piece)

    def flush_tail(self):
        logp = self.decode_window(self.ring)
        self._print(self.assembler.flush(logp))

    def _print(self, piece):
        if piece:
            print(piece, end="", flush=True)
            self.total_output += piece

    # ------------------------------------------------------------- loop --

    def process_loop(self):
        filled = 0
        buffer = np.array([], dtype=np.float32)

        while self.running:
            try:
                buffer = np.concatenate([buffer,
                                         self.audio_queue.get(timeout=0.1)])
                while True:
                    buffer = np.concatenate([buffer,
                                             self.audio_queue.get_nowait()])
            except queue.Empty:
                pass

            if filled < self.chunk_samples:
                take = min(len(buffer), self.chunk_samples - filled)
                if take > 0:
                    self.ring[filled:filled + take] = buffer[:take]
                    buffer = buffer[take:]
                    filled += take
                if filled >= self.chunk_samples:
                    self.process_window()        # first full window
                continue

            while len(buffer) >= self.stride_samples:
                s = self.stride_samples
                self.ring[:-s] = self.ring[s:]
                self.ring[-s:] = buffer[:s]
                buffer = buffer[s:]
                self.process_window()

    # ------------------------------------------------------------ start --

    def start(self):
        self.running = True

        dev_info = sd.query_devices(self.device_index, kind="input")
        native_rate = int(dev_info["default_samplerate"])

        print(f"Model sample rate: {SAMPLE_RATE} Hz")
        print(f"Device native rate: {native_rate} Hz (will resample)")
        print(f"Window: {self.chunk_duration}s, Stride: {self.stride_duration}s")
        print(f"Bandpass: {'on, %g Hz' % self.bw if self.use_bandpass else 'off'}"
              f" | normalize: peak 0.9, gain floor {self.gain_floor}")
        if self.save_audio:
            print(f"Recording session audio to: {self.save_audio}")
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
                blocksize=int(SAMPLE_RATE * 0.25),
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
            if self.recorded:
                audio = np.concatenate(self.recorded)
                write_wav(self.save_audio, audio)
                print(f"\nSaved {len(audio)/SAMPLE_RATE:.1f}s of audio "
                      f"to {self.save_audio}")


# ------------------------------------------------------------- wav mode --

def read_wav(path):
    """Read a wav file -> float32 mono at SAMPLE_RATE."""
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        width = w.getsampwidth()
        raw = w.readframes(n)
    if width == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif width == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128.0
    else:
        raise ValueError(f"unsupported sample width: {width}")
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    if sr != SAMPLE_RATE:
        src_t = np.arange(len(audio)) / sr
        dst_t = np.arange(int(len(audio) * SAMPLE_RATE / sr)) / SAMPLE_RATE
        audio = np.interp(dst_t, src_t, audio).astype(np.float32)
    return audio


def write_wav(path, audio):
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())


@torch.no_grad()
def wav_mode(args, torch_device):
    """Diagnosis mode: full-context decode vs streaming decode of a file.

    If FULL is correct and STREAM is wrong -> streaming logic problem.
    If both are wrong the same way      -> model/domain problem.
    """
    model = load_model(args.model, device=torch_device)
    audio = read_wav(args.wav)
    print(f"Loaded {args.wav}: {len(audio)/SAMPLE_RATE:.1f}s")

    # --- 1. Full-context pass: the model's best possible answer
    cond = condition(audio, not args.no_bandpass, args.bw, args.gain_floor)
    x = torch.from_numpy(cond).float().unsqueeze(0).to(torch_device)
    full = greedy_text(model(x)[0].cpu().numpy())

    # --- 2. Streaming pass: exactly what live mode would emit
    chunk = int(args.chunk * SAMPLE_RATE)
    stride = int(args.stride * SAMPLE_RATE)
    asm = StreamAssembler(args.chunk, args.stride,
                          right_margin_s=args.right_margin)
    pieces = []
    if len(audio) < chunk:
        audio = np.pad(audio, (0, chunk - len(audio)))
    pos = 0
    while pos + chunk <= len(audio):
        win = condition(audio[pos:pos + chunk], not args.no_bandpass,
                        args.bw, args.gain_floor)
        wx = torch.from_numpy(win).float().unsqueeze(0).to(torch_device)
        logp = model(wx)[0].cpu().numpy()
        if pos + chunk + stride > len(audio):          # last window
            pieces.append(asm.flush(logp, window_start_s=pos / SAMPLE_RATE))
        else:
            pieces.append(asm.push(logp))
        pos += stride
    stream = "".join(pieces)

    print("\nFULL-CONTEXT DECODE (model ceiling):")
    print(full or "(nothing)")
    print("\nSTREAMING DECODE (what live mode emits):")
    print(stream or "(nothing)")
    if full == stream:
        print("\n=> identical: streaming pipeline is lossless on this file.")
    else:
        print("\n=> differ: diff the two to see what streaming costs.")


# ----------------------------------------------------------------- main --

def list_audio_devices():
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
        description="Live CW decoder v2 — robust real-time Morse decoding")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--device", type=int, default=None,
                        help="Audio device index")
    parser.add_argument("--model", type=str, default="cw_decoder.pt")
    parser.add_argument("--wav", type=str, default=None,
                        help="Offline mode: decode a wav file (full-context "
                             "vs streaming comparison) instead of listening")
    parser.add_argument("--save-audio", type=str, default=None,
                        help="Record everything heard to this wav file")
    parser.add_argument("--chunk", type=float, default=8.0,
                        help="Decode window in seconds (default: 8; use 16 "
                             "for very slow code)")
    parser.add_argument("--stride", type=float, default=2.0,
                        help="Decode interval in seconds (default: 2)")
    parser.add_argument("--right-margin", type=float, default=2.0,
                        help="Right-context held back per window, seconds "
                             "(default: 2)")
    parser.add_argument("--bw", type=float, default=150.0,
                        help="Bandpass width in Hz (default: 150)")
    parser.add_argument("--gain-floor", type=float, default=0.05,
                        help="Min peak used for normalization; lower = more "
                             "boost for quiet audio (default: 0.05)")
    parser.add_argument("--no-bandpass", action="store_true")
    parser.add_argument("--debug", action="store_true",
                        help="Print per-window RMS and raw decodes to stderr")
    parser.add_argument("--cuda", action="store_true")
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

    if args.wav:
        wav_mode(args, torch_device)
        return

    decoder = LiveDecoder(
        model_path=args.model,
        device_index=args.device,
        chunk_duration=args.chunk,
        stride_duration=args.stride,
        torch_device=torch_device,
        use_bandpass=not args.no_bandpass,
        bw=args.bw,
        gain_floor=args.gain_floor,
        right_margin=args.right_margin,
        save_audio=args.save_audio,
        debug=args.debug,
    )
    decoder.start()


if __name__ == "__main__":
    main()