import io

import pytest
from PIL import Image

from services.image_service.pipeline.validation import ImageValidationError, validate_image


def _img_bytes(size=(300, 400), fmt="JPEG", mode="RGB"):
    buf = io.BytesIO()
    Image.new(mode, size, "red").save(buf, format=fmt)
    return buf.getvalue()


def test_valid_jpeg():
    img = validate_image(_img_bytes())
    assert img.mode == "RGB" and img.size == (300, 400)


def test_png_rgba_converted():
    assert validate_image(_img_bytes(fmt="PNG", mode="RGBA")).mode == "RGB"


def test_empty():
    with pytest.raises(ImageValidationError):
        validate_image(b"")


def test_not_an_image():
    with pytest.raises(ImageValidationError):
        validate_image(b"hello world")


def test_too_small():
    with pytest.raises(ImageValidationError):
        validate_image(_img_bytes(size=(50, 50)))


def test_unsupported_format():
    with pytest.raises(ImageValidationError):
        validate_image(_img_bytes(fmt="BMP"))
