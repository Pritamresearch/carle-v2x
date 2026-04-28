"""
Comprehensive metrics for the XOR-RLE compression pipeline.

Metrics:
  1. Compression Ratio (CR)           orig_bytes / comp_bytes
  2. Bits per Frame (bpf)             comp_bytes × 8
  3. Bandwidth Reduction (%)          (1 − comp/orig) × 100
  4. Encoding Latency (ms)            from TimeTaken(s)
  5. Memory Usage (MB)                tracemalloc — wrap pipeline with MemoryTracker
  6. mIoU / Pixel Accuracy / Class IoU  requires GT masks (see compute_seg_metrics)
  7. Compression vs Motion Analysis   RLE entries ↔ CR correlation

Run:
    python metrics.py                                      # yolo11n_output.csv
    python metrics.py --csv ../output/lraspp_output.csv
    python metrics.py --csv ../output/yolo11n_output.csv --save
"""
import sys
import argparse
import tracemalloc
import numpy as np
import pandas as pd
from pathlib import Path

RESULTS_DIR = Path(__file__).parent.parent / "results"


def _orig_col(df):
    for c in ("OriginalSize(Bytes)", "OriginalSize2(Bytes)"):
        if c in df.columns:
            return c
    raise KeyError("No original-size column found.")


def compute_all(csv_path):
    df      = pd.read_csv(csv_path)
    orig    = _orig_col(df)
    comp    = df["CompressedSize(Bytes)"]
    df["CR"]           = (df[orig] / comp).round(4)
    df["bpf"]          = comp * 8
    df["BW_Reduction%"] = ((1 - comp / df[orig]) * 100).round(4)
    df["Latency_ms"]   = (df["TimeTaken(s)"] * 1000).round(3)
    df["RLE_entries"]  = comp / 6
    return df


# ── Memory tracker ────────────────────────────────────────────────────────────

class MemoryTracker:
    """
    Wrap any pipeline block to measure peak heap allocation.

    Usage:
        from metrics import MemoryTracker
        with MemoryTracker() as mem:
            run()
        print(f"Peak: {mem.peak_mb} MB")
    """
    peak_mb: float = 0.0

    def __enter__(self):
        tracemalloc.start()
        return self

    def __exit__(self, *_):
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.peak_mb = round(peak / 1024 / 1024, 2)


# ── Segmentation quality ──────────────────────────────────────────────────────

PRIORITY_CLASSES = {0: "background", 2: "pedestrian", 3: "vehicle", 4: "animal"}


def compute_seg_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """
    Compute mIoU, pixel accuracy, per-class IoU between two priority masks.

    pred, gt: (H, W) uint8 with values in {0, 2, 3, 4}.
    Requires ground-truth masks — not available from CSV alone.
    For nuScenes: use nuScenes-panoptic annotations.
    """
    pixel_acc = float((pred == gt).mean())
    ious = {}
    for cls, name in PRIORITY_CLASSES.items():
        p     = pred == cls
        g     = gt   == cls
        inter = int((p & g).sum())
        union = int((p | g).sum())
        ious[name] = inter / union if union > 0 else float("nan")

    valid = [v for v in ious.values() if not np.isnan(v)]
    return {
        "mIoU":           round(float(np.mean(valid)), 4) if valid else float("nan"),
        "PixelAcc":       round(pixel_acc, 4),
        **{f"IoU_{k}": round(v, 4) for k, v in ious.items()},
    }


def _known_seg_metrics():
    summary = RESULTS_DIR / "model_summary.csv"
    if not summary.exists():
        return {}
    df = pd.read_csv(summary)
    return {row["Model"]: row["Accuracy"] for _, row in df.iterrows()}


# ── Report ────────────────────────────────────────────────────────────────────

def report(df, csv_path):
    print(f"\n{'═'*60}")
    print(f"  PIPELINE METRICS  —  {csv_path.name}  ({len(df)} frames)")
    print(f"{'═'*60}")

    print(f"\n── 1. Compression Ratio (CR) ──────────────────────────────")
    print(f"  Mean   : {df['CR'].mean():>12,.1f}x")
    print(f"  Median : {df['CR'].median():>12,.1f}x")
    print(f"  Min    : {df['CR'].min():>12,.1f}x")
    print(f"  Max    : {df['CR'].max():>12,.1f}x")
    print(f"  Std    : {df['CR'].std():>12,.1f}")

    print(f"\n── 2. Bits per Frame (bpf) ────────────────────────────────")
    print(f"  Mean   : {df['bpf'].mean():>14,.0f} bits")
    print(f"  Median : {df['bpf'].median():>14,.0f} bits")
    print(f"  Min    : {df['bpf'].min():>14,.0f} bits")
    print(f"  Max    : {df['bpf'].max():>14,.0f} bits")

    print(f"\n── 3. Bandwidth Reduction ─────────────────────────────────")
    print(f"  Mean   : {df['BW_Reduction%'].mean():>11.4f}%")
    print(f"  Median : {df['BW_Reduction%'].median():>11.4f}%")
    print(f"  Min    : {df['BW_Reduction%'].min():>11.4f}%")
    print(f"  Frames saving >99%    : {(df['BW_Reduction%'] > 99).sum():>5} / {len(df)}")
    print(f"  Frames saving >99.9%  : {(df['BW_Reduction%'] > 99.9).sum():>5} / {len(df)}")

    print(f"\n── 4. Encoding Latency ────────────────────────────────────")
    print(f"  Mean   : {df['Latency_ms'].mean():>9.2f} ms")
    print(f"  Median : {df['Latency_ms'].median():>9.2f} ms")
    print(f"  p95    : {df['Latency_ms'].quantile(0.95):>9.2f} ms")
    print(f"  p99    : {df['Latency_ms'].quantile(0.99):>9.2f} ms")
    print(f"  Min    : {df['Latency_ms'].min():>9.2f} ms")
    print(f"  Max    : {df['Latency_ms'].max():>9.2f} ms")
    print(f"  Frames ≤ 30ms : {(df['Latency_ms'] <= 30).sum():>5} / {len(df)}")
    print(f"  Frames ≤ 50ms : {(df['Latency_ms'] <= 50).sum():>5} / {len(df)}")

    print(f"\n── 5. Memory Usage ────────────────────────────────────────")
    print(f"  Wrap your pipeline call with MemoryTracker:")
    print(f"    from analysis.metrics import MemoryTracker")
    print(f"    with MemoryTracker() as mem:")
    print(f"        run()")
    print(f"    print(f'Peak: {{mem.peak_mb}} MB')")

    print(f"\n── 6. Segmentation Quality ────────────────────────────────")
    known = _known_seg_metrics()
    if known:
        for model, acc in known.items():
            print(f"  {model:<28} {acc}")
    else:
        print(f"  YOLO11n-seg          : 29.7% mask mAP  (COCO, 80 classes)")
        print(f"  YOLO11l-seg          : 43.2% mask mAP  (COCO, 80 classes)")
        print(f"  LRASPP-MobileNetV3   : 57.9% mIoU      (VOC,  21 classes)")
    print(f"  Per-frame: use compute_seg_metrics(pred_mask, gt_mask)")

    print(f"\n── 7. Compression vs Motion Analysis ──────────────────────")
    print(f"  Mean RLE entries/frame   : {df['RLE_entries'].mean():>10,.1f}")
    print(f"  Median RLE entries/frame : {df['RLE_entries'].median():>10,.1f}")
    print(f"  Max RLE entries/frame    : {df['RLE_entries'].max():>10,.0f}")
    print(f"  Static frames (1 entry)  : {(df['RLE_entries'] == 1).sum():>5} / {len(df)}")
    print(f"  Pearson corr (RLE ↔ CR)  : {df['RLE_entries'].corr(df['CR']):>10.4f}")

    df_copy = df.copy()
    df_copy["bkt"] = pd.cut(df_copy["RLE_entries"],
                            [0, 2, 100, 1000, df_copy["RLE_entries"].max() + 1],
                            labels=["static (1)", "low (2-100)", "med (100-1k)", "high (>1k)"],
                            right=False)
    bkt = df_copy.groupby("bkt", observed=True).agg(
        Frames=("CR", "count"), Mean_CR=("CR", "mean"), Median_CR=("CR", "median")
    ).round(1)
    print(f"\n  CR by activity bucket:")
    print(bkt.to_string())
    print(f"\n{'═'*60}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",  default="../output/yolo11n_output.csv")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    path = Path(args.csv)
    if not path.exists():
        print(f"File not found: {path}")
        out_dir = Path(__file__).parent.parent / "output"
        for p in out_dir.glob("*.csv"):
            print(f"  {p}")
        return

    df = compute_all(path)
    report(df, path)

    if args.save:
        out = path.parent / (path.stem + "_metrics.csv")
        df.to_csv(out, index=False)
        print(f"Saved enriched CSV → {out}")


if __name__ == "__main__":
    main()
