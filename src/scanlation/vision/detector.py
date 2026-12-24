"""Text and speech-bubble detectors.

RTDetrDetector: ogkalu/comic-text-and-bubble-detector (RT-DETR-v2, Apache-2.0),
classes bubble / text_bubble / text_free. Needs torch + transformers.

ContourDetector: classical OpenCV fallback with no model. It finds bright closed
bubbles with dark text inside. Good enough for clean pages, tests and the demo;
it does not find text outside bubbles.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from ..router import Router
from ..schema import BBox, Detection, GroundingOut
from .base import free_cuda, pick_device


class RTDetrDetector:
    def __init__(
        self,
        repo: str = "ogkalu/comic-text-and-bubble-detector",
        threshold: float = 0.35,
        device: str = "auto",
    ):
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self._torch = torch
        self.threshold = threshold
        self.device = pick_device(device)
        # transformers 5 types this as a backend or a (backend, kwargs) tuple; at run time
        # it is the RT-DETR image processor (D7: same boxes as on 4.57.6).
        self.processor: Any = AutoImageProcessor.from_pretrained(repo)
        self.model: Any = AutoModelForObjectDetection.from_pretrained(repo).to(self.device).eval()
        self.id2label: dict[int, str] = dict(self.model.config.id2label)

    def detect(self, image: Image.Image) -> list[Detection]:
        torch = self._torch
        rgb = image.convert("RGB")
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        result = self.processor.post_process_object_detection(
            outputs,
            target_sizes=torch.tensor([[rgb.height, rgb.width]], device=self.device),
            threshold=self.threshold,
        )[0]
        detections: list[Detection] = []
        for score, label, box in zip(
            result["scores"].tolist(),
            result["labels"].tolist(),
            result["boxes"].tolist(),
            strict=True,
        ):
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            bbox = BBox(x1=x1, y1=y1, x2=x2, y2=y2).clip(rgb.width, rgb.height)
            if bbox.area > 0:
                detections.append(
                    Detection(label=self.id2label[int(label)], bbox=bbox, score=float(score))  # type: ignore[arg-type]
                )
        return detections

    def close(self) -> None:
        self.model = None
        free_cuda()


class ContourDetector:
    def __init__(self, white_threshold: int = 215, dark_threshold: int = 110):
        self.white_threshold = white_threshold
        self.dark_threshold = dark_threshold

    def detect(self, image: Image.Image) -> list[Detection]:
        gray = np.asarray(image.convert("L"))
        height, width = gray.shape
        page_area = height * width
        bright = (gray >= self.white_threshold).astype(np.uint8) * 255
        contours, _ = cv2.findContours(bright, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if not (page_area * 0.002 <= area <= page_area * 0.25):
                continue
            hull_area = cv2.contourArea(cv2.convexHull(contour))
            if hull_area <= 0 or area / hull_area < 0.85:  # bubbles are convex blobs
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w < 24 or h < 24 or x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1:
                continue
            interior = np.zeros_like(gray, dtype=np.uint8)
            cv2.drawContours(interior, [contour], -1, 255, thickness=cv2.FILLED)
            interior = cv2.erode(interior, np.ones((7, 7), np.uint8))
            dark = (gray <= self.dark_threshold) & (interior > 0)
            ys, xs = np.nonzero(dark)
            bubble = BBox(x1=x, y1=y, x2=x + w, y2=y + h)
            if len(xs) < 12:
                continue  # an empty bubble (or a white panel): nothing to read
            text = BBox(
                x1=int(xs.min()), y1=int(ys.min()), x2=int(xs.max()) + 1, y2=int(ys.max()) + 1
            )
            if text.area > 0.9 * bubble.area:
                continue  # a white panel full of drawing, not a bubble
            detections.append(Detection(label="bubble", bbox=bubble, score=0.99))
            detections.append(Detection(label="text_bubble", bbox=text, score=0.99))
        return detections

    def close(self) -> None:
        return None


def norm1000_to_bbox(coords: list[int], width: int, height: int) -> BBox | None:
    """Convert Qwen3.5 / Qwen3-VL 0..1000 [x1, y1, x2, y2] coordinates to pixel BBox."""
    if len(coords) != 4:
        return None
    x1, y1, x2, y2 = coords
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    box = BBox(
        x1=int(round(x1 * width / 1000)),
        y1=int(round(y1 * height / 1000)),
        x2=int(round(x2 * width / 1000)),
        y2=int(round(y2 * height / 1000)),
    ).clip(width, height)
    return box if box.w >= 4 and box.h >= 4 else None


class VlmGroundingDetector:
    """General-image text-region detector using Qwen3.5 / Qwen3-VL 0..1000 grounding."""

    SYSTEM = (
        "Locate every distinct text block (headline, sign, caption, label) in the image. "
        "Return bounding boxes as [x1, y1, x2, y2] integers normalized to a 0 to 1000 grid. "
        'Reply with JSON only: {"regions": [{"bbox_2d": [x1, y1, x2, y2], "label": "text"}]}.'
    )

    def __init__(self, router: Router, role: str = "ocr"):
        self.router = router
        self.role = role

    def detect(self, image: Image.Image) -> list[Detection]:
        rgb = image.convert("RGB")
        result = self.router.chat(
            self.role,
            self.SYSTEM,
            "Detect all text blocks in this image.",
            images=[rgb],
            schema=GroundingOut,
            payload={"mode": "grounding"},
            tag="detect:vlm",
        )
        parsed = result.parsed
        if not isinstance(parsed, GroundingOut):
            return []
        detections: list[Detection] = []
        for item in parsed.regions:
            bbox = norm1000_to_bbox(item.bbox_2d, rgb.width, rgb.height)
            if bbox is not None:
                detections.append(Detection(label="text_free", bbox=bbox, score=0.9, source="vlm"))
        return detections

    def close(self) -> None:
        return None
