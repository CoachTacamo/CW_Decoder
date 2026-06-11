"""
train.py — Train the CW decoder with an SNR curriculum, then export ONNX.

Usage:
    pip install torch numpy
    python train.py --epochs 30 --batch 32

Curriculum: training starts at easy SNRs (10..30 dB) and the lower bound
anneals to -10 dB, so the model learns clean timing first, then noise.
Evaluation reports character error rate (CER) at fixed SNR points.
"""

import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from morse_data import MorseDataset, collate, IDX2CHAR
from model import CWDecoder, greedy_decode


def cer(ref, hyp):
    """Levenshtein distance / len(ref)."""
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i]
        for j, hc in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1] / len(ref)


@torch.no_grad()
def evaluate(model, device, snr_db, n=64):
    model.eval()
    ds = MorseDataset(length=n, snr_range=(snr_db, snr_db), seed=1234)
    dl = DataLoader(ds, batch_size=16, collate_fn=collate)
    total, count = 0.0, 0
    for wav, alens, labels, llens in dl:
        logp = model(wav.to(device)).cpu()
        offset = 0
        for i in range(wav.shape[0]):
            ref = "".join(IDX2CHAR[x.item()]
                          for x in labels[offset:offset + llens[i]])
            offset += llens[i]
            t = CWDecoder.output_lengths(alens[i]).item() \
                if torch.is_tensor(alens[i]) else CWDecoder.output_lengths(alens[i])
            hyp = greedy_decode(logp[i, :t], IDX2CHAR)
            total += cer(ref, hyp)
            count += 1
    return total / max(count, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps-per-epoch", type=int, default=400)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="cw_decoder.pt")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device)

    model = CWDecoder().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    for epoch in range(args.epochs):
        # --- SNR curriculum: lower bound 10 dB -> -10 dB over training
        frac = epoch / max(args.epochs - 1, 1)
        snr_lo = 10.0 - 20.0 * frac
        ds = MorseDataset(length=args.steps_per_epoch * args.batch,
                          snr_range=(snr_lo, 30.0))
        dl = DataLoader(ds, batch_size=args.batch, collate_fn=collate,
                        num_workers=4, persistent_workers=True)

        model.train()
        running = 0.0
        for step, (wav, alens, labels, llens) in enumerate(dl):
            wav, labels = wav.to(device), labels.to(device)
            logp = model(wav)                                  # (B, T, C)
            in_lens = CWDecoder.output_lengths(alens).to(device)
            loss = ctc(logp.permute(1, 0, 2), labels, in_lens, llens.to(device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            running += loss.item()
            if (step + 1) % 100 == 0:
                print(f"epoch {epoch+1} step {step+1} "
                      f"loss {running/100:.3f} snr_lo {snr_lo:.1f} dB")
                running = 0.0
        sched.step()

        scores = {s: evaluate(model, device, s) for s in (20, 5, -5)}
        print(f"== epoch {epoch+1}: CER "
              + "  ".join(f"{k}dB={v:.3f}" for k, v in scores.items()))
        torch.save(model.state_dict(), args.out)

    # ---- Export for the Pi (ONNX; quantize with onnxruntime on-device) ----
    model.eval().cpu()
    dummy = torch.randn(1, 8000 * 4)
    torch.onnx.export(
        model, dummy, "cw_decoder.onnx",
        input_names=["audio"], output_names=["logprobs"],
        dynamic_axes={"audio": {1: "samples"}, "logprobs": {1: "frames"}},
        opset_version=17,
    )
    print("saved cw_decoder.pt and cw_decoder.onnx")
    print("On the Pi:  python -m onnxruntime.quantization.preprocess ... "
          "then dynamic INT8 quantization for ~3x speedup.")


if __name__ == "__main__":
    main()
