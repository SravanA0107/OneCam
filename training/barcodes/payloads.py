"""Values printed on the label sheets. The generators never use them, so no printed label is ever seen in training."""

# assets/barcodes/onecam_demo_sheet.pdf
DEMO_PAYLOADS = [
    ("SKU", "SKU-10482"),
    ("PALLET ID", "PALLET-00251"),
    ("LOT NUMBER", "LOT-20261221"),
    ("ORDER", "ORDER-584921"),
    ("ASSET TAG", "ASSET-FL-017"),
]

# assets/barcodes/onecam_unseen_test_sheet.pdf
UNSEEN_PAYLOADS = [
    ("SKU", "SKU-77310"),
    ("PALLET ID", "PALLET-90417"),
    ("LOT NUMBER", "LOT-20270315"),
    ("ORDER", "ORDER-120938"),
    ("ASSET TAG", "ASSET-FL-233"),
]
UNSEEN_SMALL = ("SERIAL (SMALL)", "SN-552714")
UNSEEN_DAMAGED = ("BIN (DAMAGED)", "BIN-C0912")

# assets/barcodes/onecam_10_barcodes.pdf: wide bars for hand-held reading by a 720p webcam.
LARGE_PAYLOADS = [
    ("SKU", "SKU-20815"), ("PALLET ID", "PALLET-00732"), ("LOT NUMBER", "LOT-20270118"), ("ORDER", "ORDER-663047"),
    ("ASSET TAG", "ASSET-FL-042"), ("BIN LOCATION", "BIN-A1407"), ("SERIAL NUMBER", "SN-804391"),
    ("SKU", "SKU-59206"), ("PALLET ID", "PALLET-01988"), ("ORDER", "ORDER-271530"),
]

RESERVED_PAYLOADS = frozenset(
    p for _, p in DEMO_PAYLOADS + UNSEEN_PAYLOADS + [UNSEEN_SMALL, UNSEEN_DAMAGED] + LARGE_PAYLOADS
)
