# CW Decoder

A neural network-based Morse code (CW — Continuous Wave) decoder. The system takes audio input and decodes it into text using a deep learning model that combines spectral feature extraction with sequence modeling.

CW is the amateur radio term for Morse code transmission. The decoder converts raw audio waveforms of Morse code signals into their textual representation.

## Key Concepts

- **CW (Continuous Wave):** The modulation mode used for Morse code in radio communications
- **CTC (Connectionist Temporal Classification):** Likely decoding strategy, given 43 output classes (alphabet + digits + punctuation + blank token)
- **Real-time decoding:** The model architecture (CNN + RNN) suggests it may support streaming/chunked inference
