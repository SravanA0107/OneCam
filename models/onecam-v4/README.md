# OneCam v4

RF-DETR Medium that detects `person`, `barcode`, `clean_hand`, `dirty_hand` and `dirt_mark`.

| | |
|---|---|
| Base model | [RF-DETR](https://github.com/roboflow/rf-detr) Medium, COCO checkpoint, Copyright 2025 Roboflow, Inc., Apache 2.0 |
| Change | fine-tuned by Sravan Kumar Ananthaneni; the detection head has new classes |
| Training | hosted training on Roboflow, 22 December 2026, model `onecam-v4/1`; no architecture search |
| Recipe, curves | [`training/recipe.json`](../../training/recipe.json), [`results/training.json`](../../results/training.json) |
| Training images | listed with checksums in [`dataset_manifest.csv`](../../annotations/dataset_manifest.csv); sources in [DATASET](../../docs/DATASET.md) |
| Input | 576 x 576, stretched |
| `weights.pth` | 133,737,470 bytes, SHA-256 `47f8af5db0a8287e782a16ff606c99df48af1eccc33150f9d0386f6ca0326e65` |

`weights.pth`, `class_names.txt`, `inference_config.json` and `model_type.json` are the files that Roboflow Inference downloads for
`onecam-v4/1`. `model_config.json` was written for this repository and tells Inference how to load them.

**Licence:** Apache 2.0, see [LICENSE](LICENSE). Anyone who passes the weights on must keep that licence. The weights contain no
images. The training photos have CC BY, CC BY-SA, CC0 or public-domain terms, none of them non-commercial or no-derivatives, and are
credited in [`photo_credits.csv`](../../assets/photo_credits.csv) and [DATASET](../../docs/DATASET.md#sources-and-licences), which
also names a source whose origin is not certain. Whether share-alike terms of training photos reach a trained model
is legally unsettled.

**Accuracy** on held-out images, AP50: people 0.91 to 0.99, clean hands 0.85 to 0.93 (0.20 for the few clean
hands in dirty-hand photos), dirty hands 0.74 to 0.84, dirt marks 0.28 to
0.40 (real photos); barcodes 1.00 (synthetic images only). Tables, sources and method: [Validation](../../docs/VALIDATION.md).

**Limits**

- **Use a threshold per class.** All barcode training images are synthetic. On printed labels the boxes were right, but the score was
  often 0.05 to 0.5, so accept barcodes from about 0.05 and let a decoder confirm them.
- Correct dirt marks often score near 0.3. Small stains and faint soil are missed.
- Objects in the background can score up to about 0.6 as `clean_hand`.
- "Dirty" means visible surface dirt, not germs. A prototype, not a certified safety device.
