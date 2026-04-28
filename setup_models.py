"""
One-shot model setup — downloads and exports all 3 segmentation models to CoreML.
Run once before using any pipeline: python setup_models.py
"""
import sys
import torch
import torchvision
import coremltools as ct
from pathlib import Path
from ultralytics import YOLO

MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

YOLO_MODELS = [
    ("yolo11n-seg.pt", "yolo11n-seg.mlpackage"),
    ("yolo11l-seg.pt", "yolo11l-seg.mlpackage"),
]


def export_yolo(pt_name, ml_name):
    pt_path = MODELS_DIR / pt_name
    ml_path = MODELS_DIR / ml_name
    if ml_path.exists():
        print(f"  {ml_name} already exists, skipping")
        return
    print(f"  Downloading {pt_name}...")
    model = YOLO(str(pt_path))
    print(f"  Exporting to CoreML...")
    model.export(format="coreml", imgsz=640)
    exported = Path(pt_name.replace(".pt", ".mlpackage"))
    if exported.exists():
        exported.rename(MODELS_DIR / ml_name)
    print(f"  Saved {ml_name}")


def export_lraspp():
    ml_path = MODELS_DIR / "lraspp_mobilenet.mlpackage"
    if ml_path.exists():
        print(f"  lraspp_mobilenet.mlpackage already exists, skipping")
        return
    print(f"  Downloading LRASPP-MobileNetV3 weights...")
    weights = torchvision.models.segmentation.LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
    model   = torchvision.models.segmentation.lraspp_mobilenet_v3_large(weights=weights).eval()

    class Wrapper(torch.nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, x): return self.m(x)["out"]

    print(f"  Exporting to CoreML...")
    traced  = torch.jit.trace(Wrapper(model), torch.rand(1, 3, 640, 640))
    mlmodel = ct.convert(traced,
                         inputs=[ct.TensorType(name="input", shape=(1, 3, 640, 640))],
                         outputs=[ct.TensorType(name="output")],
                         compute_units=ct.ComputeUnit.ALL)
    mlmodel.save(str(ml_path))
    print(f"  Saved lraspp_mobilenet.mlpackage")


def main():
    print("=== Model Setup ===\n")
    print("YOLO models:")
    for pt, ml in YOLO_MODELS:
        export_yolo(pt, ml)
    print("\nLRASSP-MobileNetV3:")
    export_lraspp()
    print("\n=== All models ready ===")
    for f in sorted(MODELS_DIR.iterdir()):
        size = (f.stat().st_size if f.is_file()
                else sum(p.stat().st_size for p in f.rglob("*") if p.is_file())) / 1e6
        print(f"  {f.name:<40} {size:>6.1f} MB")


if __name__ == "__main__":
    main()
