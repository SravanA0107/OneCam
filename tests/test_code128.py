"""The Code 128 rule of the edge server: checksum, symbology, and the second try on small bars."""
import code128
import cv2
import numpy as np
import pytest

from training.barcodes.symbology import modules


def draw(pattern: str, px: int = 3) -> np.ndarray:
    bars = np.repeat(np.array([0 if m == "1" else 255 for m in pattern], np.uint8), px)
    return cv2.cvtColor(cv2.copyMakeBorder(np.tile(bars, (90, 1)), 30, 30, 12 * px, 12 * px, cv2.BORDER_CONSTANT, value=255), 8)


def test_a_valid_code_is_read_and_a_wrong_check_character_is_not():
    a, b = modules("code128", "SKU-10482"), modules("code128", "SKU-10483")
    assert [c.text for c in code128.read_code128(draw(a))] == ["SKU-10482"]
    assert code128.read_code128(draw(a[:-24] + b[-24:])) == []  # check character (11 modules) and stop (13) of another value


@pytest.mark.parametrize("symbology,payload", [("ean13", "4006381333931"), ("code39", "BIN-A1407")])
def test_other_symbologies_are_not_read(symbology, payload):
    assert code128.read_code128(draw(modules(symbology, payload))) == []


def test_the_second_try_reads_small_blurred_bars_in_the_right_place():
    small = cv2.resize(draw(modules("code128", "SKU-10482"), 6), None, fx=0.275, fy=0.275, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 0.75)
    assert code128._read(small, formats=code128.zxingcpp.BarcodeFormat.Code128) == []
    code, = code128.read_code128(small)
    left, right = code.position.top_left.x, code.position.bottom_right.x
    assert code.text == "SKU-10482" and 0 < left < 40 and small.shape[1] - 40 < right < small.shape[1]
