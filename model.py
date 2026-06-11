"""model.py — Spectrogram front-end + CNN + BiLSTM + CTC head for CW decoding.

~2M parameters: real-time on a Pi 5 CPU after INT8/ONNX export.
"""

import torch
import torch.nn as nn

# CTC vocabulary (from morse_data.py)
VOCAB = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,?/= ")
NUM_CLASSES = len(VOCAB) + 1  # 42 chars + CTC blank = 43
CHAR2IDX = {c: i + 1 for i, c in enumerate(VOCAB)}
IDX2CHAR = {i + 1: c for i, c in enumerate(VOCAB)}
IDX2CHAR[0] = ""  # blank

SAMPLE_RATE = 8000
N_FFT = 256
HOP = 64            # frame rate = 8000/64 = 125 fps -> 8 ms resolution
N_BINS = N_FFT // 2 + 1  # 129


class LogSpectrogram(nn.Module):
    """STFT log-magnitude. Linear bins beat mel here: CW is one narrow tone."""

    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(N_FFT))

    def forward(self, wav):                      # (B, T)
        spec = torch.stft(wav, N_FFT, HOP, window=self.window,
                          return_complex=True, center=True)
        return torch.log1p(spec.abs())           # (B, F, T')


class CWDecoder(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, hidden=192):
        super().__init__()
        self.frontend = LogSpectrogram()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=(2, 1), padding=1),  # halve freq only
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=(2, 2), padding=1), # freq/2, time/2
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=(2, 1), padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
        )
        feat_freq = ((N_BINS + 1) // 2 + 1) // 2
        feat_freq = (feat_freq + 1) // 2          # after 3 freq-halvings
        self.proj = nn.Linear(64 * feat_freq, hidden)
        self.rnn = nn.LSTM(hidden, hidden, num_layers=3, batch_first=True,
                           bidirectional=True, dropout=0.1)
        self.head = nn.Linear(2 * hidden, num_classes)

    def forward(self, wav):                       # (B, T) float waveform
        x = self.frontend(wav).unsqueeze(1)       # (B, 1, F, T')
        x = self.cnn(x)                           # (B, C, F', T'')
        b, c, f, t = x.shape
        x = x.permute(0, 3, 1, 2).reshape(b, t, c * f)
        x = self.proj(x)
        x, _ = self.rnn(x)
        return self.head(x).log_softmax(-1)       # (B, T'', classes)

    @staticmethod
    def output_lengths(input_samples):
        """Map raw-audio lengths -> CTC frame lengths (stft center + time/2)."""
        frames = input_samples // HOP + 1
        return frames // 2


def greedy_decode(logprobs, idx2char=None, blank_threshold=-0.25):
    """logprobs: (T, classes). Collapse repeats, drop blanks.

    blank_threshold: if the top class log-probability is below this,
    treat the frame as blank. Suppresses low-confidence spurious chars.
    -0.25 means ~78% confidence minimum.
    """
    if idx2char is None:
        idx2char = IDX2CHAR
    ids = logprobs.argmax(-1).tolist()
    probs = logprobs.max(-1).values.tolist()
    out, prev = [], -1
    for i, p in zip(ids, probs):
        if p < blank_threshold:
            i = 0  # treat as blank
        if i != prev and i != 0:
            out.append(idx2char.get(i, ""))
        prev = i
    return "".join(out)


def load_model(path="cw_decoder_fully_trained.pt", device="cpu"):
    """Load the pretrained CW decoder model."""
    model = CWDecoder()
    state_dict = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    return model


if __name__ == "__main__":
    m = CWDecoder()
    n_params = sum(p.numel() for p in m.parameters())
    print(f"params: {n_params/1e6:.2f}M")
    y = m(torch.randn(2, SAMPLE_RATE * 4))
    print("output:", y.shape)
