from dataclasses import dataclass
from functools import lru_cache

from PIL import Image
from ultralytics import YOLO
from ultralytics.engine.results import Results

from services.image_service.core.config import settings

# Fashionpedia: 0-26 = garments & accessories, 27-45 = garment parts (not searchable)

SEARCHABLE_MAX_CLASS_ID = 26


@dataclass
class Detection:
    class_id: int
    label: str
    confidence: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in original image pixels


class DetectorNotAvailable(RuntimeError):
    pass


@lru_cache(maxsize=1)
def get_detector() -> YOLO:
    path = settings.YOLO_WEIGHTS_PATH
    if not path.exists():
        raise DetectorNotAvailable(f"YOLO weights not found at {path}")
    model = YOLO(str(path))
    model.to(settings.DEVICE)
    return model


def detect_items(img: Image.Image) -> list[Detection]:
    """Detect searchable fashion items in an RGB PIL image."""
    model = get_detector()
    results = model.predict(
        img,
        conf=settings.YOLO_CONF_THRESHOLD,
        imgsz=settings.YOLO_IMG_SIZE,
        device=settings.DEVICE,
        verbose=False,
    )
    result = next(iter(results), None)
    if not isinstance(result, Results) or result.boxes is None:
        return []

    w, h = img.size
    detections: list[Detection] = []
    for box in result.boxes:
        cls_id = int(box.cls.item())
        if cls_id > SEARCHABLE_MAX_CLASS_ID:
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in box.xyxy[0].tolist())
        detections.append(
            Detection(
                class_id=cls_id,
                label=model.names[cls_id],
                confidence=round(float(box.conf.item()), 4),
                box=(max(0, x1), max(0, y1), min(w, x2), min(h, y2)),
            )
        )

    detections.sort(key=lambda d: d.confidence, reverse=True)
    return detections[: settings.MAX_CROPS]