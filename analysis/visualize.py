"""
Overlay the priority mask on a nuScenes frame and save to output/visuals/.
Run: python visualize.py [--n 10] [--csv ../output/yolo11n_output.csv]
"""
import sys
import argparse
import ast
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "core"))
from decode_rle import rle_decode
from nuscenes_loader import DATAROOT

PALETTE = {
    0: (0,   0,   0),    # background — black
    2: (0,   255, 127),  # pedestrian — green
    3: (30,  144, 255),  # vehicle    — blue
    4: (255, 165, 0),    # animal     — orange
}
ALPHA = 0.45


def overlay(img_path, rle_code):
    img      = cv2.imread(img_path)
    H, W     = img.shape[:2]
    mask     = rle_decode(rle_code, H, W)

    colour = np.zeros_like(img)
    for cls_id, bgr in PALETTE.items():
        colour[mask == cls_id] = bgr[::-1]

    blended = cv2.addWeighted(img, 1 - ALPHA, colour, ALPHA, 0)

    for cls_id, bgr in PALETTE.items():
        if cls_id == 0:
            continue
        ys, xs = np.where(mask == cls_id)
        if len(xs) == 0:
            continue
        cv2.rectangle(blended, (xs.min(), ys.min()), (xs.max(), ys.max()), bgr[::-1], 2)

    labels = {2: "Pedestrian", 3: "Vehicle", 4: "Animal"}
    for i, (cls_id, name) in enumerate(
        {k: v for k, v in labels.items() if (mask == k).any()}.items()
    ):
        cv2.putText(blended, name, (10, 30 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, PALETTE[cls_id][::-1], 2)

    return blended


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n",   type=int, default=10)
    parser.add_argument("--csv", default="../output/yolo11n_output.csv")
    args = parser.parse_args()

    df      = pd.read_csv(args.csv)
    out_dir = Path(__file__).parent.parent / "output" / "visuals"
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for _, row in df.iterrows():
        if saved >= args.n:
            break
        img_path = str(DATAROOT / "samples" / row["Camera"] / row["Image2"])
        if not Path(img_path).exists():
            continue

        rle = ast.literal_eval(row["RLE_Code"]) if isinstance(row["RLE_Code"], str) else row["RLE_Code"]
        vis = overlay(img_path, rle)

        out_name = f"{row['Scene']}_{row['Camera']}_{row['Image2']}"
        cv2.imwrite(str(out_dir / out_name), vis)
        print(f"Saved: {out_name}")
        saved += 1

    print(f"\nDone. {saved} visuals saved to {out_dir}/")


if __name__ == "__main__":
    run()
