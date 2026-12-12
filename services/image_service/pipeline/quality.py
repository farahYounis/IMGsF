from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from services.image_service.core.config import settings

ANALYSIS_SIDE = 512          # analyze at a fixed size so thresholds are stable
MIN_BRIGHTNESS = 15.0        # mean gray level (0-255) below this = too dark
MAX_BRIGHTNESS = 250.0       # above this = washed out
WARN_MARGIN = 1.5            # blur score < threshold * margin -> warning only


class ImageQualityError(ValueError):
    """Raised when an image is too poor to search with. Message is user-safe."""


@dataclass
class QualityReport:
    blur_score: float
    brightness: float
    warnings: list[str] = field(default_factory=list)


def _to_gray(img: Image.Image) -> np.ndarray:
    small = img.copy()
    small.thumbnail((ANALYSIS_SIDE, ANALYSIS_SIDE))
    return cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2GRAY)


def check_quality(img: Image.Image) -> QualityReport:
    """Check a validated RGB image. Raises ImageQualityError if unusable."""
    gray = _to_gray(img)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())

    report = QualityReport(blur_score=round(blur_score, 2), brightness=round(brightness, 2))

    if blur_score < settings.BLUR_THRESHOLD:
        raise ImageQualityError("Image is too blurry. Please upload a sharper photo.")
    if brightness < MIN_BRIGHTNESS:
        raise ImageQualityError("Image is too dark. Please upload a better-lit photo.")
    if brightness > MAX_BRIGHTNESS:
        raise ImageQualityError("Image is overexposed. Please upload a better-lit photo.")

    if blur_score < settings.BLUR_THRESHOLD * WARN_MARGIN:
        report.warnings.append("Image is slightly blurry; results may be less accurate.")

    return report