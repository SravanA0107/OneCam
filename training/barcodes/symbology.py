"""Barcode bar patterns. Labels are drawn from them, so every bounding box is exact."""
import barcode


def modules(symbology: str, payload: str) -> str:
    """The bars (1) and gaps (0) of a barcode, without its quiet zone."""
    if symbology == "code128":
        bc = barcode.get_barcode_class("code128")(payload)
    elif symbology == "ean13":
        bc = barcode.get_barcode_class("ean13")(payload[:12])
    elif symbology == "code39":
        bc = barcode.get_barcode_class("code39")(payload, add_checksum=False)
    else:
        raise ValueError(symbology)
    return bc.build()[0]


def decoded_text(symbology: str, payload: str) -> str:
    """What a decoder returns for this payload: EAN-13 includes its check digit."""
    if symbology == "ean13":
        return barcode.get_barcode_class("ean13")(payload[:12]).get_fullcode()
    return payload


def runs(mods: str):
    """Yield (start_module, width_modules) for each bar."""
    i, n = 0, len(mods)
    while i < n:
        if mods[i] == "1":
            j = i
            while j < n and mods[j] == "1":
                j += 1
            yield i, j - i
            i = j
        else:
            i += 1
