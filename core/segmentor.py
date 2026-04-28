import numpy as np
import cv2
from ultralytics import YOLO

# COCO class ID → priority class (0 = ignore)
_LUT = np.zeros(80, dtype=np.uint8)
_LUT[0] = 2                              # person       → pedestrian
_LUT[[2, 3, 5, 7]] = 3                  # car/moto/bus/truck → vehicle
_LUT[[15, 16, 17, 18, 19, 20]] = 4      # cat/dog/horse/sheep/cow/elephant → animal

# Minimum confidence to accept a detection (filters false positives)
# Lower = more detections, higher = fewer but more certain
DEFAULT_CONF = 0.35


class YOLOSegmentor:
    def __init__(self, model_path="models/yolo11n-seg.mlpackage", device="cpu",
                 imgsz=640, conf=DEFAULT_CONF):
        self.model  = YOLO(model_path)
        self.device = device
        self.imgsz  = imgsz
        self.conf   = conf
        self._warmup()

    def _warmup(self):
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        for _ in range(5):
            self.model.predict(dummy, device=self.device, imgsz=self.imgsz,
                               conf=self.conf, verbose=False)

    def get_mask(self, img_path):
        """Run YOLO segmentation, return (H, W) uint8 priority mask."""
        results = self.model.predict(
            img_path, device=self.device, imgsz=self.imgsz,
            conf=self.conf, verbose=False
        )
        result = results[0]
        H, W   = result.orig_shape

        mask = np.zeros((H, W), dtype=np.uint8)
        if result.masks is None:
            return mask

        seg_masks  = result.masks.data.cpu().numpy()           # (N, h, w) float
        classes    = result.boxes.cls.cpu().numpy().astype(int) # (N,)
        priorities = _LUT[np.clip(classes, 0, 79)]

        for i, p in enumerate(priorities):
            if p > 0:
                m = cv2.resize(seg_masks[i], (W, H), interpolation=cv2.INTER_NEAREST)
                mask[m > 0.5] = p

        return mask
