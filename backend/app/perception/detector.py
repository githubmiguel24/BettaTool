# Fine-tuned YOLO fish detector wrapper for automatic fin-preserving cropping before HRNet.
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_DETECTOR: "FishDetector | None" = None


@dataclass(frozen=True)
class DetectionResult:
    crop_xyxy: tuple[int, int, int, int]
    box_xyxy: tuple[float, float, float, float] | None
    confidence: float | None
    num_detections: int
    used_fallback: bool


def compute_padded_crop(
    box_xyxy: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    padding_frac: float = 0.15,
) -> tuple[int, int, int, int]:
    """Expand a detected [x1, y1, x2, y2] fish box by padding_frac on each side and clamp to image bounds."""
    x1, y1, x2, y2 = box_xyxy
    bw = max(0.0, float(x2 - x1))
    bh = max(0.0, float(y2 - y1))
    cx1 = max(0, int(x1 - padding_frac * bw))
    cy1 = max(0, int(y1 - padding_frac * bh))
    cx2 = min(image_width, int(x2 + padding_frac * bw))
    cy2 = min(image_height, int(y2 + padding_frac * bh))
    if cx2 <= cx1 or cy2 <= cy1:
        return (0, 0, image_width, image_height)
    return (cx1, cy1, cx2, cy2)


class FishDetector:
    """Thin cached wrapper around Ultralytics YOLO for single-betta fin-preserving crops."""

    def __init__(
        self,
        weights_path: str | Path,
        device: str = "cpu",
        conf: float = 0.10,
        iou: float = 0.70,
        padding_frac: float = 0.15,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.device = device
        self.conf = conf
        self.iou = iou
        self.padding_frac = padding_frac
        self._model = None

        if self.weights_path.is_file():
            from ultralytics import YOLO  # noqa: PLC0415

            self._model = YOLO(str(self.weights_path))
            logger.info("Loaded fish detector weights from %s (device=%s)", self.weights_path, self.device)
        else:
            logger.warning(
                "Fish detector weights not found at %s; falling back to full-image preprocessing.",
                self.weights_path,
            )

    @property
    def available(self) -> bool:
        return self._model is not None

    def detect_crop(self, image_rgb: np.ndarray) -> DetectionResult:
        """Detect primary betta fish in an RGB (H, W, 3) image and return a 15%-padded crop box."""
        h, w = image_rgb.shape[:2]
        if self._model is None:
            return DetectionResult(
                crop_xyxy=(0, 0, w, h),
                box_xyxy=None,
                confidence=None,
                num_detections=0,
                used_fallback=True,
            )

        # Ultralytics expects OpenCV BGR order for numpy array inputs; convert from RGB to match file-path decoding.
        image_bgr = np.ascontiguousarray(image_rgb[:, :, ::-1])
        pred_device: int | str = 0 if (self.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        result = self._model.predict(
            source=image_bgr,
            conf=self.conf,
            iou=self.iou,
            device=pred_device,
            verbose=False,
        )[0]

        if result.boxes is None or len(result.boxes) == 0:
            logger.warning("Fish detector found 0 boxes; falling back to full image.")
            return DetectionResult(
                crop_xyxy=(0, 0, w, h),
                box_xyxy=None,
                confidence=None,
                num_detections=0,
                used_fallback=True,
            )

        scores = result.boxes.conf.cpu().numpy()
        boxes = result.boxes.xyxy.cpu().numpy()
        best_idx = int(np.argmax(scores))
        best_box = tuple(float(v) for v in boxes[best_idx])
        best_score = float(scores[best_idx])
        crop = compute_padded_crop(best_box, image_width=w, image_height=h, padding_frac=self.padding_frac)

        if len(scores) > 1:
            logger.info(
                "Fish detector found %d candidates; selecting highest-confidence box (conf=%.3f).",
                len(scores),
                best_score,
            )

        return DetectionResult(
            crop_xyxy=crop,
            box_xyxy=best_box,
            confidence=best_score,
            num_detections=int(len(scores)),
            used_fallback=False,
        )


def load_fish_detector(force_reload: bool = False) -> FishDetector:
    global _DETECTOR
    if _DETECTOR is not None and not force_reload:
        return _DETECTOR
    with _LOCK:
        if _DETECTOR is not None and not force_reload:
            return _DETECTOR
        from app.core.config import settings  # noqa: PLC0415
        from app.perception.loader import _resolve_device  # noqa: PLC0415

        device = _resolve_device(settings.device)
        _DETECTOR = FishDetector(
            weights_path=settings.detector_checkpoint_path,
            device=device,
            conf=settings.detector_conf_threshold,
            iou=settings.detector_iou_threshold,
            padding_frac=settings.detector_padding_frac,
        )
        return _DETECTOR


def reset_fish_detector() -> None:
    global _DETECTOR
    with _LOCK:
        _DETECTOR = None
