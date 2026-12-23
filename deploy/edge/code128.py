"""Code 128 only, and a second try on an enlarged, sharpened picture, for the native Barcode Detection block.

The block calls zxingcpp.read_barcodes(image) with every symbology on. Some of those have no check digit, so stripes or text can
come back as a value. Code 128 has a start, a stop and a mod 103 check character, which zxing-cpp verifies before it returns a
value. install() narrows the library call that the block makes; the block and the Workflow stay unchanged.
"""
from types import SimpleNamespace

import cv2
import numpy as np
import zxingcpp

CORNERS = ("top_left", "top_right", "bottom_right", "bottom_left")
MAX_SIDE = 1000  # px; a larger crop has wide enough bars already
_read = zxingcpp.read_barcodes


def read_code128(image: np.ndarray) -> list:
    found = _read(image, formats=zxingcpp.BarcodeFormat.Code128)
    if found or not image.size or max(image.shape[:2]) > MAX_SIDE:
        return found
    large = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    sharp = cv2.addWeighted(large, 2.2, cv2.GaussianBlur(large, (0, 0), 2.0), -1.2, 0)
    return [SimpleNamespace(text=code.text, position=SimpleNamespace(**{
                c: SimpleNamespace(x=getattr(code.position, c).x / 2, y=getattr(code.position, c).y / 2) for c in CORNERS}))
            for code in _read(sharp, formats=zxingcpp.BarcodeFormat.Code128)]


def install() -> None:
    zxingcpp.read_barcodes = read_code128
