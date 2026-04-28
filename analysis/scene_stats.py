"""
Per-scene and per-camera breakdown of timing and compression from any output CSV.
Run: python scene_stats.py [--csv ../output/yolo11n_output.csv]
"""
import argparse
import ast
import pandas as pd
from pathlib import Path


def load(csv_path):
    df = pd.read_csv(csv_path)
    df["ratio"]       = (df["OriginalSize2(Bytes)"] / df["CompressedSize(Bytes)"]).round(2)
    df["rle_entries"] = df["CompressedSize(Bytes)"] / 6  # each entry = 3 ints × 2 bytes
    df["time_ms"]     = df["TimeTaken(s)"] * 1000
    return df


def print_section(title, grp, df):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")
    agg = df.groupby(grp).agg(
        frames    =("time_ms",     "count"),
        avg_ms    =("time_ms",     "mean"),
        min_ms    =("time_ms",     "min"),
        max_ms    =("time_ms",     "max"),
        avg_ratio =("ratio",       "mean"),
        avg_rle   =("rle_entries", "mean"),
    ).reset_index()
    agg = agg.rename(columns={grp: "Group"})
    agg["avg_ms"]    = agg["avg_ms"].round(1)
    agg["min_ms"]    = agg["min_ms"].round(1)
    agg["max_ms"]    = agg["max_ms"].round(1)
    agg["avg_ratio"] = agg["avg_ratio"].round(0).astype(int)
    agg["avg_rle"]   = agg["avg_rle"].round(0).astype(int)
    print(agg.to_string(index=False))


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="../output/yolo11n_output.csv",
                        help="Path to pipeline output CSV")
    args = parser.parse_args()

    path = Path(args.csv)
    if not path.exists():
        print(f"File not found: {path}")
        print("Run a pipeline first: python pipelines/yolo11n.py")
        return

    df = load(path)
    print(f"\nCSV: {path}  |  Total frames: {len(df)}")

    print_section("By Scene",  "Scene",  df)
    print_section("By Camera", "Camera", df)

    print(f"\n{'─'*60}")
    print(f"  Overall Summary")
    print(f"{'─'*60}")
    print(f"  Avg time       : {df['time_ms'].mean():.1f}ms")
    print(f"  Fastest frame  : {df['time_ms'].min():.1f}ms  ({df.loc[df['time_ms'].idxmin(), 'Image2']})")
    print(f"  Slowest frame  : {df['time_ms'].max():.1f}ms  ({df.loc[df['time_ms'].idxmax(), 'Image2']})")
    print(f"  Avg ratio      : {df['ratio'].mean():.0f}x")
    print(f"  Frames ≤30ms   : {(df['time_ms'] <= 30).sum()} / {len(df)}")


if __name__ == "__main__":
    run()
