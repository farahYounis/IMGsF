from dataclasses import dataclass

from PIL import Image

from services.image_service.pipeline.detection import Detection

PADDING_RATIO = 0.08     # extra context around each box
MIN_CROP_SIDE = 48       # ignore boxes smaller than this (px)


@dataclass
class Crop:
    image: Image.Image
    label: str                       # detected class, or "full_image"
    confidence: float
    box: tuple[int, int, int, int]   # padded box in original image pixels


def _pad_box(box, w, h):
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * PADDING_RATIO, (y2 - y1) * PADDING_RATIO
    return (
        max(0, int(x1 - px)),
        max(0, int(y1 - py)),
        min(w, int(x2 + px)),
        min(h, int(y2 + py)),
    )


def crop_items(img: Image.Image, detections: list[Detection]) -> list[Crop]:
    """Turn detections into image crops. Falls back to the full image."""
    w, h = img.size
    crops: list[Crop] = []

    for det in detections:
        box = _pad_box(det.box, w, h)
        if min(box[2] - box[0], box[3] - box[1]) < MIN_CROP_SIDE:
            continue
        crops.append(Crop(img.crop(box), det.label, det.confidence, box))

    if not crops:
        crops.append(Crop(img, "full_image", 1.0, (0, 0, w, h)))

    return crops