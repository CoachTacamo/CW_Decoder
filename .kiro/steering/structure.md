# Project Structure

```
CW_Decoder/
├── .kiro/
│   └── steering/          # AI assistant steering documents
├── cw_decoder.pt          # Trained PyTorch model weights (state_dict)
├── model.py               # Model architecture definition (Conv2d CNN + BiLSTM)
├── live_decode.py          # Real-time audio capture and decoding script
├── requirements.txt       # Python dependencies
└── venv/                  # Virtual environment (not committed)
```

## Current State

The repository contains the trained model and a live inference script that captures system audio for real-time CW decoding.

## Expected Structure (as code is added)

```
CW_Decoder/
├── .kiro/
│   └── steering/
├── cw_decoder.pt          # Trained model weights
├── model.py               # Model architecture definition (CNN + BiRNN + Head)
├── inference.py           # Audio-to-text inference pipeline
├── train.py               # Training loop and configuration
├── dataset.py             # Dataset loading and audio preprocessing
├── decode.py              # CTC decoding (greedy/beam search)
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
└── data/                  # Training/test audio samples (not committed)
```

## Conventions

- Model weights go in the project root as `.pt` files
- The model's internal name is `cw_decoder` (matches the archive namespace in the `.pt` file)
- Audio preprocessing (windowing) is part of the model itself, not a separate step
