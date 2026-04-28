"""
LRASPP-MobileNetV3 pipeline (semantic segmentation, CoreML).

Why this model:
- Lite R-ASPP architecture with MobileNetV3 backbone
- 57.9% mIoU semantic segmentation — directly outputs per-pixel class labels
- 21 VOC classes including person, car, bus, motorbike, dog, horse, cow, sheep, cat

VOC class → priority:
  person(15)                          → 2 (pedestrian)
  bus(6), car(7), motorbike(14)       → 3 (vehicle)
  cat(8), cow(10), dog(12),
  horse(13), sheep(17)                → 4 (animal)
"""
import sys
import time
import numpy as np
import cv2
import coremltools as ct
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "core"))
from nuscenes_loader import load_nusc, iter_all_cameras
from xor_rle import xor_and_compress, human_readable_bytes

OUTPUT_CSV = Path(__file__).parent.parent / "output" / "lraspp_output.csv"
MODEL_PATH = Path(__file__).parent.parent / "models" / "lraspp_mobilenet.mlpackage"

_VOC_LUT = np.zeros(21, dtype=np.uint8)
_VOC_LUT[15]                  = 2   # person
_VOC_LUT[[6, 7, 14]]          = 3   # bus, car, motorbike
_VOC_LUT[[8, 10, 12, 13, 17]] = 4   # cat, cow, dog, horse, sheep

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class LRASSPSegmentor:
    def __init__(self, model_path, imgsz=640):
        self.model = ct.models.MLModel(str(model_path))
        self.imgsz = imgsz
        self._warmup()

    def _warmup(self):
        dummy = np.zeros((1, 3, self.imgsz, self.imgsz), dtype=np.float32)
        for _ in range(5):
            self.model.predict({"input": dummy})

    def get_mask(self, img_path):
        """Return (H, W) uint8 priority mask at original image resolution."""
        raw = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        orig_h, orig_w = raw.shape[:2]

        resized  = cv2.resize(raw, (self.imgsz, self.imgsz))
        tensor   = ((resized / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)[None].astype(np.float32)

        out      = self.model.predict({"input": tensor})
        logits   = list(out.values())[0][0]
        voc_mask = np.argmax(logits, axis=0).astype(np.uint8)

        priority = _VOC_LUT[voc_mask]
        priority = cv2.resize(priority, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        return priority


def run():
    print("Loading nuScenes...")
    nusc = load_nusc()

    print("Loading LRASPP-MobileNetV3 on CoreML/Neural Engine (warming up)...")
    seg = LRASSPSegmentor(MODEL_PATH, imgsz=640)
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

    out_dir    = Path(__file__).parent.parent / "output"
    nano_csv   = out_dir / "yolo11n_output.csv"
    large_csv  = out_dir / "yolo11l_output.csv"

    print(f"\n{'':=<65}")
    print(f"  3-WAY COMPARISON: YOLO11n  |  YOLO11l  |  LRASPP-MobileNetV3")
    print(f"{'':=<65}")
    print(f"{'Metric':<32} {'YOLO11n':>10} {'YOLO11l':>10} {'LRASPP':>10}")
    print("-" * 65)

    rows_cmp = [
        ("Avg time (ms)",         "TimeTaken(s)", lambda x: f"{x*1000:.1f}", "mean"),
        ("Min time (ms)",         "TimeTaken(s)", lambda x: f"{x*1000:.1f}", "min"),
        ("Max time (ms)",         "TimeTaken(s)", lambda x: f"{x*1000:.1f}", "max"),
        ("Frames ≤30ms",          "TimeTaken(s)", lambda x: str(int(x)),     "lte30"),
        ("Avg compression ratio", "ratio",        lambda x: f"{x:.1f}",      "mean"),
        ("Avg RLE entries/frame", "rle_entries",  lambda x: f"{x:.0f}",      "mean"),
        ("Model type",            None,           None,                       "static"),
        ("Accuracy metric",       None,           None,                       "static2"),
        ("Model size",            None,           None,                       "static3"),
    ]
    statics = {
        "static":  ("Instance seg", "Instance seg", "Semantic seg"),
        "static2": ("29.7% mAP",    "43.2% mAP",    "57.9% mIoU"),
        "static3": ("5.9MB",        "53.1MB",        "14.2MB"),
    }

    def get_val(dff, col, agg):
        if agg == "mean":  return dff[col].mean()
        if agg == "min":   return dff[col].min()
        if agg == "max":   return dff[col].max()
        if agg == "lte30": return (dff[col] <= 0.030).sum()

    for label, col, fmt, agg in rows_cmp:
        if agg.startswith("static"):
            vals = statics[agg]
            print(f"{label:<32} {vals[0]:>10} {vals[1]:>10} {vals[2]:>10}")
            continue
        results = []
        for path in [nano_csv, large_csv, None]:
            if path is None:
                results.append(fmt(get_val(df, col, agg)))
            elif path.exists():
                d = pd.read_csv(path)
                d["ratio"]       = (d["OriginalSize2(Bytes)"] / d["CompressedSize(Bytes)"]).round(2)
                d["rle_entries"] = d["RLE_Code"].apply(len)
                results.append(fmt(get_val(d, col, agg)))
            else:
                results.append("N/A")
        print(f"{label:<32} {results[0]:>10} {results[1]:>10} {results[2]:>10}")

    print(f"{'':=<65}")


if __name__ == "__main__":
    run()
