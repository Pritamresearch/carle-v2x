"""
YOLO11l-seg pipeline — higher accuracy vs YOLO11n-seg.
YOLO11l-seg: 43.2% mask mAP  |  YOLO11n-seg: 29.7% mask mAP
"""
import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "core"))
from nuscenes_loader import load_nusc, iter_all_cameras
from segmentor import YOLOSegmentor
from xor_rle import xor_and_compress, human_readable_bytes

OUTPUT_CSV = Path(__file__).parent.parent / "output" / "yolo11l_output.csv"
MODEL_PATH = Path(__file__).parent.parent / "models" / "yolo11l-seg.mlpackage"


def run():
    print("Loading nuScenes...")
    nusc = load_nusc()

    print("Loading YOLO11l-seg on CoreML/Neural Engine (warming up)...")
    seg = YOLOSegmentor(model_path=str(MODEL_PATH), device="cpu", imgsz=640)
    print("Ready.\n")

    rows       = []
    prev_state = {}

    for img_path, timestamp, scene_name, camera, token in iter_all_cameras(nusc):
        t_start = time.perf_counter()

        cur_mask = seg.get_mask(img_path)

        key  = (scene_name, camera)
        prev = prev_state.get(key)
        if prev is None:
            blank = np.zeros_like(cur_mask)
            rle, total_px, changed_px, orig_bytes, comp_bytes = xor_and_compress(cur_mask, blank)
            img1_name = "blank"
            img1_size = 0
        else:
            prev_mask, prev_path = prev
            rle, total_px, changed_px, orig_bytes, comp_bytes = xor_and_compress(cur_mask, prev_mask)
            img1_name = Path(prev_path).name
            img1_size = Path(prev_path).stat().st_size

        time_taken = round(time.perf_counter() - t_start, 4)
        img2_size  = Path(img_path).stat().st_size

        rows.append({
            "Scene":                  scene_name,
            "Camera":                 camera,
            "Image1":                 img1_name,
            "Image2":                 Path(img_path).name,
            "OriginalSize1(Bytes)":   img1_size,
            "OriginalSize2(Bytes)":   img2_size,
            "OriginalSize1_HR":       human_readable_bytes(img1_size),
            "OriginalSize2_HR":       human_readable_bytes(img2_size),
            "CompressedSize(Bytes)":  comp_bytes,
            "CompressedSize_HR":      human_readable_bytes(comp_bytes),
            "TimeTaken(s)":           time_taken,
            "RLE_Code":               rle,
        })

        prev_state[key] = (cur_mask, img_path)

        print(
            f"[{scene_name}][{camera}] {Path(img_path).name} | "
            f"changed={changed_px:>7} px | "
            f"entries={len(rle):>5} | "
            f"ratio={round(img2_size/comp_bytes,1) if comp_bytes else 0:>8}x | "
            f"time={time_taken:.3f}s"
        )

    OUTPUT_CSV.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved {len(rows)} rows → {OUTPUT_CSV}")

    df = pd.DataFrame(rows)
    df["ratio"]       = (df["OriginalSize2(Bytes)"] / df["CompressedSize(Bytes)"]).round(2)
    df["rle_entries"] = df["RLE_Code"].apply(len)
    print(f"\n--- YOLO11l-seg Results ---")
    print(f"Total avg:     {df['TimeTaken(s)'].mean()*1000:.1f}ms  (min {df['TimeTaken(s)'].min()*1000:.1f} / max {df['TimeTaken(s)'].max()*1000:.1f})")
    print(f"Frames ≤70ms:  {(df['TimeTaken(s)'] <= 0.070).sum()} / {len(df)}")
    print(f"Avg ratio:     {df['ratio'].mean():.1f}x")
    print(f"Avg RLE entries/frame: {df['rle_entries'].mean():.0f}")


if __name__ == "__main__":
    run()
