"""
Single-frame benchmark — times all 3 models on the same nuScenes frames.
Run: python benchmark.py [--frames N] [--camera CAM_FRONT]
"""
import sys
import argparse
import time
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "core"))
sys.path.insert(0, str(Path(__file__).parent.parent / "pipelines"))
from nuscenes_loader import load_nusc, DATAROOT
from segmentor import YOLOSegmentor
from lraspp import LRASSPSegmentor
from xor_rle import xor_and_compress

MODELS_DIR = Path(__file__).parent.parent / "models"

MODELS = {
    "YOLO11n-seg":        (MODELS_DIR / "yolo11n-seg.mlpackage", "yolo"),
    "YOLO11l-seg":        (MODELS_DIR / "yolo11l-seg.mlpackage", "yolo"),
    "LRASPP-MobileNetV3": (MODELS_DIR / "lraspp_mobilenet.mlpackage", "lraspp"),
}


def load_segmentors():
    segs = {}
    for name, (path, kind) in MODELS.items():
        if not path.exists():
            print(f"  Skipping {name} — model not found at {path}")
            continue
        print(f"  Loading {name}...")
        if kind == "yolo":
            segs[name] = YOLOSegmentor(model_path=str(path), device="cpu", imgsz=640)
        else:
            segs[name] = LRASSPSegmentor(model_path=path, imgsz=640)
    return segs


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--camera", default="CAM_FRONT")
    args = parser.parse_args()

    print("Loading nuScenes...")
    nusc = load_nusc()

    print("Warming up models...")
    segs = load_segmentors()
    print()

    frames = []
    for scene in nusc.scene:
        token = scene["first_sample_token"]
        while token and len(frames) < args.frames:
            sample = nusc.get("sample", token)
            cam    = nusc.get("sample_data", sample["data"][args.camera])
            frames.append(str(DATAROOT / cam["filename"]))
            token  = sample["next"]
        if len(frames) >= args.frames:
            break

    print(f"Benchmarking {len(frames)} frames on {args.camera}\n")
    print(f"{'Frame':<10} " + "  ".join(f"{n:>22}" for n in segs))
    print("-" * (10 + 24 * len(segs)))

    totals = {n: [] for n in segs}
    prev   = {n: None for n in segs}

    for i, img_path in enumerate(frames):
        row = f"Frame {i+1:<4}"
        for name, seg in segs.items():
            t0   = time.perf_counter()
            mask = seg.get_mask(img_path)
            ref  = prev[name] if prev[name] is not None else np.zeros_like(mask)
            xor_and_compress(mask, ref)
            ms   = (time.perf_counter() - t0) * 1000
            totals[name].append(ms)
            prev[name] = mask
            row += f"  {ms:>20.1f}ms"
        print(row)

    print("-" * (10 + 24 * len(segs)))
    avg_row = f"{'Avg':<10}"
    for name in segs:
        avg_row += f"  {sum(totals[name])/len(totals[name]):>20.1f}ms"
    print(avg_row)

    winner = min(segs, key=lambda n: sum(totals[n]) / len(totals[n]))
    print(f"\nFastest: {winner}")


if __name__ == "__main__":
    run()
