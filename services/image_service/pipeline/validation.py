import io

from PIL import Image, ImageOps, UnidentifiedImageError

from services.image_service.core.config import settings


class ImageValidationError(ValueError):
    """Raised when uploaded image bytes fail validation. Message is user-safe."""


def validate_image(data: bytes) -> Image.Image:
    """Validate raw image bytes and return an EXIF-oriented RGB PIL Image."""
    if not data:
        raise ImageValidationError("Uploaded image is empty.")

    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    if len(data) > max_bytes:
        raise ImageValidationError(
            f"Image exceeds maximum upload size of {settings.MAX_UPLOAD_MB} MB."
        )

    try:
        with Image.open(io.BytesIO(data)) as img:
            fmt = (img.format or "").upper()
            if fmt not in settings.ALLOWED_FORMATS:
                allowed = ", ".join(sorted(settings.ALLOWED_FORMATS))
                raise ImageValidationError(
                    f"Unsupported image format '{fmt or 'unknown'}'. Allowed: {allowed}."
                )
            img.load()
            rgb = ImageOps.exif_transpose(img).convert("RGB")
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("Invalid or corrupted image file.") from exc

    if min(rgb.size) < settings.MIN_IMAGE_SIDE:
        raise ImageValidationError(
            f"Image is too small (minimum side is {settings.MIN_IMAGE_SIDE}px)."
        )

    return rgb
