# CARLE-V2X
### Camera-Aware RLE Compression for Autonomous Vehicle Data

A real-time semantic segmentation and XOR delta compression pipeline designed for autonomous vehicle camera streams. Built on the nuScenes mini dataset, CARLE-V2X achieves up to **6271x compression** with sub-30ms latency by exploiting frame-to-frame sparsity.

---

## How It Works

```
Input Frame Pair → Semantic Segmentation → Priority Mask
→ XOR Delta (frame[t] ⊕ frame[t-1]) → Sparse Delta
→ RLE Encode [[start, length, value], ...]
→ CSV Output with compression metrics
```

Most pixels in consecutive driving frames don't change. A car shifting slightly, a pedestrian walking — these sparse changes compress to a handful of integers instead of millions of raw pixel values.

**Priority classes detected:**
| Class | Label |
|---|---|
| Pedestrian | 2 |
| Vehicle (car, bus, truck, motorcycle) | 3 |
| Animal | 4 |
| Background | 0 (ignored) |

---

## Models & Results

Benchmarked on nuScenes mini — 10 scenes, 6 cameras, 2424 frames total.

| Model | Avg Latency | Frames ≤ 30ms | Compression Ratio | mAP / mIoU |
|---|---|---|---|---|
| YOLO11n-seg | 60.4 ms | 590 / 2424 | **6271x** | 29.7% mAP |
| YOLO11l-seg | 112.7 ms | 0 / 2424 | 4724x | 43.2% mAP |
| LRASPP-MobileNetV3 | 48 ms | — | 4237x | 57.9% mIoU |

All models exported to **CoreML** for Apple Neural Engine acceleration.

---

## Repository Structure

```
carle-v2x/
├── core/
│   ├── xor_rle.py          # XOR delta + RLE encode/decode
│   ├── segmentor.py        # YOLO wrapper, COCO → priority class remapping
│   ├── nuscenes_loader.py  # nuScenes mini dataset iterator (6 cameras)
│   └── decode_rle.py       # Reconstruct masks from RLE codes
├── pipelines/
│   ├── yolo11n.py          # YOLO11n-seg pipeline
│   ├── yolo11l.py          # YOLO11l-seg pipeline
│   └── lraspp.py           # LRASPP-MobileNetV3 pipeline
├── analysis/
│   ├── benchmark.py        # Side-by-side model timing
│   ├── metrics.py          # Compression ratio & latency stats
│   ├── scene_stats.py      # Per-scene / per-camera breakdown
│   └── visualize.py        # Mask overlay visualization
├── results/
│   ├── compression_output.csv    # Algorithm comparison across methods
│   ├── yolo11n_nuscenes.csv      # Full pipeline output (2424 rows)
│   ├── yolo11l_nuscenes.csv
│   ├── lraspp_nuscenes.csv
│   └── model_summary.csv         # Model benchmarking summary
├── output_images/
│   ├── Code/
│   ├── Output/
│   └── Graphs/
└── setup_models.py         # One-shot model download & CoreML export
```

---

## RLE Format

Each compressed frame is stored as a list of `[start, length, value]` entries:

```python
# Example: 1.44M pixel frame with one small pedestrian region
[[0, 820000, 0], [820000, 400, 2], [820400, 619600, 0]]
# 3 entries × 6 bytes = 18 bytes vs 1.44MB raw → ~80,000x compression
```

- `start` — pixel index in flattened array
- `length` — run length
- `value` — priority class (0=background, 2=pedestrian, 3=vehicle, 4=animal)

---

## Setup

```bash
pip install ultralytics nuscenes-devkit torch torchvision opencv-python
python setup_models.py   # downloads and exports models to CoreML
```

---

## Author

**Hridam Biswas** — KIIT University  
Research focus: edge compression for autonomous vehicle perception systems
