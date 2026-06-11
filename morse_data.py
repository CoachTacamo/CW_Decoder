"""
morse_data.py — Synthetic CW (Morse) audio generation with HF-band augmentations.

Generates infinite labeled training data: clean keying -> hand-timing jitter,
QSB fading, QRM (interfering CW), white/pink noise at a target SNR, and
frequency drift. Used by train.py via MorseDataset.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

SAMPLE_RATE = 8000  # CW tones live well below 1 kHz; 8 kHz is plenty

MORSE = {
    'A': '.-', 'B': '-...', 'C': '-.-.', 'D': '-..', 'E': '.', 'F': '..-.',
    'G': '--.', 'H': '....', 'I': '..', 'J': '.---', 'K': '-.-', 'L': '.-..',
    'M': '--', 'N': '-.', 'O': '---', 'P': '.--.', 'Q': '--.-', 'R': '.-.',
    'S': '...', 'T': '-', 'U': '..-', 'V': '...-', 'W': '.--', 'X': '-..-',
    'Y': '-.--', 'Z': '--..',
    '0': '-----', '1': '.----', '2': '..---', '3': '...--', '4': '....-',
    '5': '.....', '6': '-....', '7': '--...', '8': '---..', '9': '----.',
    '.': '.-.-.-', ',': '--..--', '?': '..--..', '/': '-..-.', '=': '-...-',
}

# CTC vocabulary: index 0 is the blank
VOCAB = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,?/= "]
CHAR2IDX = {c: i + 1 for i, c in enumerate(VOCAB)}   # 1..len(VOCAB)
IDX2CHAR = {i + 1: c for i, c in enumerate(VOCAB)}
NUM_CLASSES = len(VOCAB) + 1  # + CTC blank


# ---------------------------------------------------------------- text -----

CALL_PREFIXES = ["K", "W", "N", "KA", "KB", "WB", "VE", "G", "DL", "JA", "EA", "F", "I", "SM"]

def random_callsign(rng):
    return (rng.choice(CALL_PREFIXES)
            + str(rng.integers(0, 10))
            + "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
                                 size=rng.integers(1, 4))))

def random_qso_text(rng):
    """QSO-flavored phrases mixed with random groups, so the model sees both."""
    c1, c2 = random_callsign(rng), random_callsign(rng)
    rst = f"5{rng.integers(1,10)}{rng.integers(1,10)}"
    templates = [
        f"CQ CQ CQ DE {c1} {c1} K",
        f"{c1} DE {c2} {c2} K",
        f"R R TNX FER CALL UR RST {rst} {rst} =",
        f"UR RST {rst} = NAME HR IS BOB BOB = QTH DENVER CO =",
        f"FB TNX RPT UR {rst} = RIG HR IS 100 W TO DIPOLE = HW? {c1} DE {c2} K",
        f"73 73 ES GUD DX {c1} DE {c2} SK",
        f"QRZ? DE {c1} K",
        f"PSE QRS QRS = WX HR RAIN ES COLD =",
        " ".join("".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"),
                                    size=5)) for _ in range(rng.integers(2, 5))),
    ]
    return str(templates[rng.integers(0, len(templates))])


# --------------------------------------------------------------- audio -----

def text_to_keying(text, wpm, rng, jitter=0.0):
    """Return on/off keying envelope (list of (is_on, seconds)) for text.
    jitter: fractional std-dev of element-length error (hand keying)."""
    unit = 1.2 / wpm
    def j(n_units):
        d = n_units * unit
        if jitter > 0:
            d *= max(0.3, 1.0 + rng.normal(0, jitter))
        return d

    segs = []
    words = text.strip().split(" ")
    for wi, word in enumerate(words):
        for ci, ch in enumerate(word):
            code = MORSE.get(ch)
            if code is None:
                continue
            for ei, el in enumerate(code):
                segs.append((True, j(1 if el == '.' else 3)))
                if ei < len(code) - 1:
                    segs.append((False, j(1)))
            if ci < len(word) - 1:
                segs.append((False, j(3)))
        if wi < len(words) - 1:
            segs.append((False, j(7)))
    return segs


def keying_to_audio(segs, tone_hz, sr=SAMPLE_RATE, rise_ms=5.0, drift_hz_per_s=0.0):
    """Render keying segments to a sine tone with raised-cosine edges."""
    total = sum(d for _, d in segs) + 0.3
    n = int(total * sr)
    t = np.arange(n) / sr
    freq = tone_hz + drift_hz_per_s * t
    phase = 2 * np.pi * np.cumsum(freq) / sr
    carrier = np.sin(phase)

    env = np.zeros(n)
    pos = int(0.15 * sr)  # small lead-in
    edge = int(rise_ms / 1000 * sr)
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, max(edge, 2))))
    for on, dur in segs:
        ln = int(dur * sr)
        if on and ln > 0:
            e = np.ones(ln)
            k = min(edge, ln // 2)
            if k > 1:
                e[:k] = ramp[:k]
                e[-k:] = ramp[:k][::-1]
            env[pos:pos + ln] = e[:max(0, n - pos)][:ln]
        pos += ln
    return (carrier * env).astype(np.float32)


def pink_noise(n, rng):
    """Approximate pink noise via filtered white noise (Voss-ish, cheap)."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    f = np.fft.rfftfreq(n, 1 / SAMPLE_RATE)
    f[0] = 1.0
    spec /= np.sqrt(f)
    return np.fft.irfft(spec, n).astype(np.float32)


def add_impairments(sig, rng, snr_db, qrm_prob=0.5, qsb_prob=0.6):
    n = len(sig)
    out = sig.copy()

    # QSB: slow multiplicative fading
    if rng.random() < qsb_prob:
        rate = rng.uniform(0.05, 0.5)  # Hz
        depth = rng.uniform(0.2, 0.9)
        t = np.arange(n) / SAMPLE_RATE
        fade = 1.0 - depth * 0.5 * (1 + np.sin(2 * np.pi * rate * t + rng.uniform(0, 6.28)))
        out *= fade.astype(np.float32)

    # QRM: a second, weaker CW signal at an offset frequency
    if rng.random() < qrm_prob:
        qtext = random_qso_text(rng)
        qsegs = text_to_keying(qtext, wpm=rng.uniform(10, 35), rng=rng, jitter=0.1)
        qrm = keying_to_audio(qsegs, tone_hz=rng.uniform(300, 1100))
        qrm = qrm[:n] if len(qrm) >= n else np.pad(qrm, (0, n - len(qrm)))
        out += qrm * rng.uniform(0.1, 0.7)

    # Noise mix (white + pink) at target SNR relative to the desired signal
    noise = 0.6 * rng.standard_normal(n).astype(np.float32) + 0.4 * pink_noise(n, rng)
    sig_p = np.mean(sig ** 2) + 1e-12
    noise_p = np.mean(noise ** 2) + 1e-12
    noise *= np.sqrt(sig_p / noise_p / (10 ** (snr_db / 10)))
    out += noise

    # Static crashes (impulse bursts), occasionally
    if rng.random() < 0.3:
        for _ in range(rng.integers(1, 5)):
            i = rng.integers(0, max(1, n - 400))
            out[i:i + 400] += rng.standard_normal(400).astype(np.float32) * rng.uniform(1, 4)

    peak = np.max(np.abs(out)) + 1e-9
    return (out / peak * 0.9).astype(np.float32)


# ------------------------------------------------------------- dataset -----

class MorseDataset(Dataset):
    """Infinite-style synthetic dataset. snr_range is updated by curriculum."""

    def __init__(self, length=20000, snr_range=(0.0, 30.0),
                 wpm_range=(8.0, 38.0), seed=None):
        self.length = length
        self.snr_range = list(snr_range)
        self.wpm_range = wpm_range
        self.seed = seed

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        rng = np.random.default_rng(None if self.seed is None else self.seed + idx)
        text = random_qso_text(rng)
        # Keep clips bounded (~12 s max) by truncating long texts at slow speeds
        wpm = rng.uniform(*self.wpm_range)
        max_chars = int(wpm * 12 / 12)  # rough chars-per-12s at this speed
        text = text[:max(8, max_chars)].strip()

        segs = text_to_keying(text, wpm, rng, jitter=rng.uniform(0.0, 0.18))
        audio = keying_to_audio(
            segs,
            tone_hz=rng.uniform(350, 1000),
            drift_hz_per_s=rng.uniform(-3, 3) if rng.random() < 0.3 else 0.0,
        )
        snr = rng.uniform(*self.snr_range)
        audio = add_impairments(audio, rng, snr_db=snr)

        labels = torch.tensor([CHAR2IDX[c] for c in text if c in CHAR2IDX],
                              dtype=torch.long)
        return torch.from_numpy(audio), labels


def collate(batch):
    """Pad audio to max length; return CTC-style label lengths."""
    audios, labels = zip(*batch)
    alens = torch.tensor([a.shape[0] for a in audios])
    llens = torch.tensor([l.shape[0] for l in labels])
    amax = int(alens.max())
    apad = torch.zeros(len(batch), amax)
    for i, a in enumerate(audios):
        apad[i, :a.shape[0]] = a
    lcat = torch.cat(labels)
    return apad, alens, lcat, llens


if __name__ == "__main__":
    # Quick smoke test: write one sample to a wav file
    import wave
    ds = MorseDataset(length=1, snr_range=(5, 5), seed=42)
    audio, labels = ds[0]
    print("text:", "".join(IDX2CHAR[i.item()] for i in labels))
    pcm = (audio.numpy() * 32767).astype(np.int16)
    with wave.open("sample.wav", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    print("wrote sample.wav,", len(pcm) / SAMPLE_RATE, "s")
