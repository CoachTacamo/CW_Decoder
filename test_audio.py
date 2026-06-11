#!/usr/bin/env python3
"""Quick diagnostic: records 3 seconds from a device and shows audio levels.

Usage:
    python test_audio.py --device 7
    python test_audio.py --device 7 --save   # also writes test_capture.wav
"""

import argparse
import numpy as np
import sounddevice as sd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, required=True, help="Device index")
    parser.add_argument("--rate", type=int, default=8000)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--save", action="store_true", help="Save to test_capture.wav")
    args = parser.parse_args()

    print(f"Recording {args.duration}s from device [{args.device}] at {args.rate} Hz...")
    print("(Play some CW audio in the browser now)")
    print()
    print(">>> Open pavucontrol -> Recording tab NOW <<<")
    print(">>> Set this app's source to 'Monitor of CW_Capture' <<<")
    print()

    # Record in a loop showing live levels so you have time to switch in pavucontrol
    block_size = int(args.rate * 0.5)  # 500ms blocks
    blocks = int(args.duration / 0.5)
    all_audio = []

    def callback(indata, frames, time_info, status):
        all_audio.append(indata[:, 0].copy())
        peak = np.max(np.abs(indata))
        bar = "█" * int(peak * 50)
        print(f"  Level: {peak:.4f} |{bar}", flush=True)

    with sd.InputStream(samplerate=args.rate, channels=1, dtype="float32",
                        device=args.device, blocksize=block_size,
                        callback=callback):
        print(f"  Monitoring for {args.duration}s...")
        sd.sleep(int(args.duration * 1000))

    if all_audio:
        audio = np.concatenate(all_audio)
    else:
        audio = np.zeros(int(args.duration * args.rate), dtype=np.float32)

    peak = np.max(np.abs(audio))
    rms = np.sqrt(np.mean(audio ** 2))

    print(f"  Peak amplitude: {peak:.6f}")
    print(f"  RMS level:      {rms:.6f}")
    print(f"  Peak dBFS:      {20 * np.log10(peak + 1e-10):.1f} dB")
    print(f"  RMS dBFS:       {20 * np.log10(rms + 1e-10):.1f} dB")
    print()

    if peak < 0.001:
        print("  ❌ No signal detected! This device isn't receiving audio.")
        print("     Check pavucontrol -> Recording tab while this script runs.")
        print("     Make sure it shows this app reading from the monitor source.")
    elif peak < 0.01:
        print("  ⚠️  Very weak signal. Audio is coming through but barely.")
    else:
        print("  ✅ Signal looks good! This device is receiving audio.")

    if args.save:
        import wave
        pcm = (audio * 32767).astype(np.int16)
        with wave.open("test_capture.wav", "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(args.rate)
            w.writeframes(pcm.tobytes())
        print(f"\n  Saved to test_capture.wav ({len(pcm)/args.rate:.1f}s)")


if __name__ == "__main__":
    main()
