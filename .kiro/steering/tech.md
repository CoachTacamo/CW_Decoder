# Tech Stack

## Core Framework

- **PyTorch** — model definition, training, and inference
- **Python 3** — primary language

## Model Architecture

The `cw_decoder.pt` model (confirmed via state_dict inspection):

1. **Frontend:** Learnable STFT window (256 samples), hop_length=128, producing 129 freq bins
2. **CNN:** 3× [Conv2d(3×3, stride=(1,2), padding=1) + BatchNorm2d + ReLU]
   - Channels: 1 → 32 → 32 → 64
   - Freq dimension: 129 → 65 → 33 → 17 (stride=2 in freq, stride=1 in time)
3. **Projection:** Linear(1088, 192) — flattens 64×17 freq features per timestep
4. **RNN:** LSTM(input=192, hidden=192, num_layers=3, bidirectional=True)
5. **Head:** Linear(384, 43) — 43 output classes (CTC blank + 42 characters)

Input: audio at 8 kHz → STFT → magnitude spectrogram (1, 1, T, 129) → model → (T, 1, 43)

## Dependencies

- `torch` (PyTorch ≥ 2.0)
- `numpy`
- `sounddevice` (for real-time audio capture via PortAudio/PipeWire)

## Common Commands

```bash
# Setup
python3 -m venv venv
source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy sounddevice

# List audio devices (find monitor for system audio capture)
python live_decode.py --list-devices

# Live decode from system audio (Web SDR, etc.)
python live_decode.py --device <MONITOR_INDEX>

# Live decode with GPU
python live_decode.py --device <INDEX> --cuda
```

## Notes

- Model was trained on CUDA (`cuda:0` referenced in weight metadata)
- Weights are stored as float32
- Total model size: ~2.6M parameters (lightweight, runs fine on CPU)
- Expected sample rate: 8000 Hz
- CTC decoding with greedy search (no beam search needed for real-time)
