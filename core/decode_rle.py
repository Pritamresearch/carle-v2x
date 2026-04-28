"""
Reconstruct a priority mask from an RLE_Code entry in the output CSV.
Format: [[start, length, value], ...]
"""
import numpy as np
import ast


def rle_decode(rle_code, height, width):
    """Reconstruct (H, W) uint8 mask from [[start, length, value], ...] RLE."""
    mask = np.zeros(height * width, dtype=np.uint8)
    for start, length, value in rle_code:
        mask[start: start + length] = value
    return mask.reshape(height, width)


def decode_row(row, height=900, width=1600):
    """Decode a single CSV row into a (H, W) uint8 priority mask."""
    """Decode a single CSV row's RLE_Code string into a mask array."""
    rle = ast.literal_eval(row["RLE_Code"]) if isinstance(row["RLE_Code"], str) else row["RLE_Code"]
    return rle_decode(rle, height, width)


if __name__ == "__main__":
    import pandas as pd
    from pathlib import Path

    csv = Path("output/pipeline_output.csv")
    df  = pd.read_csv(csv)
    row = df.iloc[5]

    mask = decode_row(row)
    unique, counts = np.unique(mask, return_counts=True)

    print(f"Frame : {row['Image2']}")
    print(f"Scene : {row['Scene']}  Camera: {row['Camera']}")
    print(f"Shape : {mask.shape}")
    print(f"Classes found:")
    labels = {0: "background", 2: "pedestrian", 3: "vehicle", 4: "animal"}
    for cls, cnt in zip(unique, counts):
        pct = cnt / mask.size * 100
        print(f"  {labels.get(int(cls), str(cls)):<12} ({cls})  {cnt:>8} px  {pct:>5.2f}%")
