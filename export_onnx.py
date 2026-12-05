"""Export the trained PyTorch checkpoints to ONNX for the browser demo.

The static GitHub Pages demo in ``docs/`` runs the exact same preprocessing as
``src.predict`` (4 kHz log-mel, 3-window context, optional TTA) and executes the
models with ONNX Runtime Web, entirely in the browser. This script produces
those assets:

    docs/models/apnea_cnn.onnx      compact CNN classifier
    docs/models/apnea_crnn.onnx     CNN + BiGRU classifier
    docs/models/mel_filters.f32     64 x 257 Slaney mel filterbank (float32)
    docs/models/model_meta.json     feature/model/threshold metadata

Usage:
    python export_onnx.py                 # export + verify both models
    python export_onnx.py --models cnn    # just the CNN
    python export_onnx.py --no-verify     # skip the ONNX Runtime check

Requires ``onnx`` + ``onnxruntime`` in addition to the training requirements:

    pip install onnx onnxruntime
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src import config
from src.models import build_model
from src.norm import load_norm
from src.spec_cache import expected_frames


def export_model(name: str, out_dir: Path, opset: int) -> dict:
    """Export one checkpoint and return its metadata entry."""
    ckpt_path = config.CHECKPOINT_DIR / f"best_{name}.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    context = int(ckpt.get("context", config.CONTEXT_WINDOWS))
    model = build_model(name, in_ch=context)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    dummy = torch.zeros(1, context, config.N_MELS, expected_frames(), dtype=torch.float32)
    onnx_path = out_dir / f"apnea_{name}.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["audio"],
        output_names=["logits"],
        dynamic_axes={
            "audio": {0: "batch", 3: "time"},
            "logits": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,               # TorchScript exporter: stable dynamic GRU shapes
    )

    return {
        "file": onnx_path.name,
        "threshold": float(ckpt.get("threshold", 0.5)),
        "context": context,
        "val_macro_f1": float(ckpt.get("val_macro_f1", float("nan"))),
        "epoch": int(ckpt.get("epoch", -1)),
        "input": "audio",
        "output": "logits",
        "params": int(sum(p.numel() for p in model.parameters())),
        "bytes": int(onnx_path.stat().st_size),
    }


def verify_onnx(name: str, meta: dict, out_dir: Path) -> None:
    """Compare ONNX Runtime probabilities with PyTorch on two input shapes."""
    import onnxruntime as ort

    ckpt = torch.load(config.CHECKPOINT_DIR / f"best_{name}.pt",
                      map_location="cpu", weights_only=False)
    model = build_model(name, in_ch=int(meta["context"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    session = ort.InferenceSession(str(out_dir / meta["file"]),
                                   providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(0)
    for batch, time in ((2, expected_frames()), (5, 201)):
        x = rng.standard_normal(
            (batch, int(meta["context"]), config.N_MELS, time)).astype(np.float32)
        with torch.no_grad():
            ref = torch.softmax(model(torch.from_numpy(x)), dim=1).numpy()
        out = session.run(None, {"audio": x})[0]
        got = torch.softmax(torch.from_numpy(out), dim=1).numpy()
        max_diff = float(np.abs(got - ref).max())
        print(f"  verify {name}: batch={batch} time={time} "
              f"max |Δprob| = {max_diff:.2e}")
        if max_diff > 1e-5:
            raise SystemExit(f"ONNX parity check failed for {name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path,
                    default=config.PROJECT_ROOT / "docs" / "models")
    ap.add_argument("--models", default="cnn,crnn",
                    help="comma-separated checkpoints to export (default: cnn,crnn)")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--no-verify", action="store_true",
                    help="skip the ONNX Runtime parity check")
    args = ap.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [n.strip() for n in args.models.split(",") if n.strip()]
    for name in names:
        if name not in {"cnn", "crnn"}:
            raise SystemExit(f"Unknown model '{name}' (choose cnn, crnn)")

    norm = load_norm()
    if norm is None:
        raise SystemExit("Missing checkpoints/norm.json — run training/evaluation first.")

    # The filterbank is generated once in Python so the browser does not have to
    # reproduce librosa's Slaney mel scale (which is easy to get subtly wrong).
    import librosa

    filters = librosa.filters.mel(
        sr=config.TARGET_SR, n_fft=config.N_FFT, n_mels=config.N_MELS,
        fmin=0.0, fmax=None, htk=False, norm="slaney").astype("<f4")
    (out_dir / "mel_filters.f32").write_bytes(filters.tobytes(order="C"))
    print(f"Wrote mel filterbank {filters.shape} -> {out_dir / 'mel_filters.f32'}")

    models = {}
    for name in names:
        print(f"Exporting {name} ...")
        models[name] = export_model(name, out_dir, args.opset)
        print(f"  -> {models[name]['file']} "
              f"({models[name]['bytes'] / 1024:.0f} KB, "
              f"{models[name]['params']:,} params, "
              f"threshold {models[name]['threshold']:.3f})")
        if not args.no_verify:
            verify_onnx(name, models[name], out_dir)

    contexts = {m["context"] for m in models.values()}
    thresholds = [m["threshold"] for m in models.values()]
    meta = {
        "generated_by": "export_onnx.py",
        "sample_rate": config.TARGET_SR,
        "n_fft": config.N_FFT,
        "hop_length": config.HOP_LENGTH,
        "n_mels": config.N_MELS,
        "win_sec": config.WIN_SEC,
        "hop_sec": config.HOP_SEC,
        "context_windows": max(contexts),
        "expected_frames": expected_frames(),
        "normalization": {"mean": float(norm[0]), "std": float(norm[1])},
        "mel_filters": {
            "file": "mel_filters.f32",
            "shape": [config.N_MELS, config.N_FFT // 2 + 1],
            "dtype": "float32",
            "scale": "slaney",
        },
        "models": models,
        "default_model": "ensemble" if len(models) > 1 else names[0],
        "ensemble_threshold": float(np.mean(thresholds)),
        "min_event_sec": config.MIN_EVENT_SEC,
        "max_gap_sec": config.MAX_GAP_SEC,
        "demo_max_sec": 300,
        "max_analysis_sec": 43200,
        "pipeline": (
            "resample to 4 kHz -> centered Hann STFT (n_fft 512, hop 128) -> "
            "Slaney mel 64 -> power_to_db(ref=max, top_db=80) -> train mean/std "
            "z-score -> 3-window context -> CNN/CRNN -> softmax -> TTA average "
            "over context offsets -1/0/+1 -> threshold"
        ),
    }
    meta_path = out_dir / "model_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {meta_path}")
    print("Browser demo assets are ready under docs/models/.")


if __name__ == "__main__":
    main()
