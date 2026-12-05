"""Noise-robustness benchmark: run the trained model(s) on the clean full
night plus every noisy copy in ``noise_test_data/`` and print a readable
clean-vs-noisy comparison.

Usage:
    python run_noise_benchmark.py                      # ensemble, all files
    python run_noise_benchmark.py --model cnn          # single model
    python run_noise_benchmark.py --no-tta             # disable test-time aug
    python run_noise_benchmark.py --threshold 0.5      # override threshold

Reads ``noise_test_data/manifest.json`` for the file list (falls back to
globbing ``*.wav``). Writes to ``noise_test_data/``:
    per_window_probs_full.csv   per-window probs/labels for every level
    noise_benchmark_summary.json   numbers + settings (machine-readable)
    results_table.md            the comparison table (markdown)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.predict import predict_file

DATA_DIR = Path("noise_test_data")
CLEAN_FALLBACK = Path("data/20210928B/20210928B.wav")


def level_files(data_dir: Path) -> list[tuple[str, float | None, Path]]:
    """Return ``[(level, snr_db, path), ...]`` with clean first."""
    manifest = data_dir / "manifest.json"
    if manifest.exists():
        m = json.loads(manifest.read_text())
        out: list[tuple[str, float | None, Path]] = []
        for f in m["files"]:
            p = data_dir / f["name"] if (data_dir / f["name"]).exists() \
                else Path(m["source"]).parent / f["name"] \
                if (Path(m["source"]).parent / f["name"]).exists() \
                else None
            if p is None:
                # original clean lives outside noise_test_data/
                src = Path(m["source"])
                p = src if src.exists() else None
            if p is None:
                print(f"  ! missing file for {f['name']}, skipping")
                continue
            tag = Path(f["name"]).stem.replace("20210928B_", "")
            out.append((tag, f.get("snr_db"), p))
        return out
    # fallback: every wav in the folder + the original recording as clean
    out = []
    if CLEAN_FALLBACK.exists():
        out.append(("clean", None, CLEAN_FALLBACK))
    for w in sorted(data_dir.glob("*.wav")):
        out.append((w.stem, None, w))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="ensemble",
                    help="'ensemble' or comma-separated among cnn,crnn")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args()

    names = ["cnn", "crnn"] if args.model == "ensemble" else args.model.split(",")
    files = level_files(args.data_dir)
    print(f"Model(s): {names}   TTA: {not args.no_tta}   files: {len(files)}",
          flush=True)

    results: dict[str, dict] = {}
    order: list[str] = []
    snrs: dict[str, float | None] = {}
    starts = None
    for level, snr, path in files:
        print(f"\n===== {level}  ({path}) =====", flush=True)
        s, probs, labels, ahi, events, hours = predict_file(
            path, names, args.threshold, not args.no_tta,
            start=None, end=None)
        if starts is None:
            starts = np.asarray(s)
        results[level] = {"probs": np.asarray(probs),
                          "labels": np.asarray(labels),
                          "ahi": float(ahi), "events": int(events),
                          "hours": float(hours),
                          "npos": int(np.asarray(labels).sum()),
                          "n": len(probs)}
        order.append(level)
        snrs[level] = snr
        r = results[level]
        print(f"-> windows={r['n']} pos={r['npos']} events={r['events']} "
              f"AHI={r['ahi']:.2f} meanProb={r['probs'].mean():.4f}", flush=True)

    clean_key = order[0]
    clean_p = results[clean_key]["probs"]
    clean_l = results[clean_key]["labels"]

    header = (f"{'level':<22}{'SNR':>7}{'pos':>9}{'events':>8}{'AHI':>8}"
              f"{'meanProb':>10}{'mean|dP|':>10}{'flips':>8}{'flip%':>8}")
    print(f"\n===== vs {clean_key} (diff) =====")
    print(header)
    rows = []
    for level in order:
        r = results[level]
        mad = float(np.mean(np.abs(r["probs"] - clean_p)))
        flips = int((r["labels"] != clean_l).sum())
        snr = snrs[level]
        line = (f"{level:<22}{str(snr):>7}{r['npos']:>4}/{r['n']:<4}"
                f"{r['events']:>8}{r['ahi']:>8.2f}"
                f"{r['probs'].mean():>10.4f}{mad:>10.4f}"
                f"{flips:>8}{100*flips/r['n']:>7.1f}%")
        print(line)
        rows.append({"level": level, "snr_db": snr, "windows": r["n"],
                     "positive": r["npos"], "events": r["events"],
                     "ahi": round(r["ahi"], 2),
                     "mean_prob": round(float(r["probs"].mean()), 4),
                     "mean_abs_dprob_vs_clean": round(mad, 4),
                     "flipped_vs_clean": flips,
                     "flip_pct": round(100 * flips / r["n"], 2)})

    out = args.data_dir
    # one row per window, probs/labels for every level
    wide = pd.DataFrame({"t_start": starts})
    for lv in order:
        wide[f"prob_{lv}"] = results[lv]["probs"]
        wide[f"label_{lv}"] = results[lv]["labels"]
    wide.to_csv(out / "per_window_probs_full.csv", index=False)

    (out / "noise_benchmark_summary.json").write_text(json.dumps(
        {"model": names, "tta": not args.no_tta,
         "clean_ref": clean_key, "rows": rows}, indent=2))
    md = ["# Noise benchmark (full night, vs " + clean_key + ")", "",
          "| level | SNR (dB) | pos/windows | events | AHI | meanProb | "
          r"mean|dP| | flips | flip% |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['level']} | {r['snr_db']} | "
                  f"{r['positive']}/{r['windows']} | {r['events']} | "
                  f"{r['ahi']} | {r['mean_prob']} | "
                  f"{r['mean_abs_dprob_vs_clean']} | {r['flipped_vs_clean']} | "
                  f"{r['flip_pct']} |")
    (out / "results_table.md").write_text("\n".join(md) + "\n")
    print(f"\nWrote {out / 'per_window_probs_full.csv'}, "
          f"{out / 'noise_benchmark_summary.json'}, {out / 'results_table.md'}")


if __name__ == "__main__":
    main()
