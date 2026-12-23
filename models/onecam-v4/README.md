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
credited in [`photo_credits.csv`](../../assets/photo_credits.csv). Whether share-alike terms of training photos reach a trained model
is legally unsettled.

**Accuracy and limits:** [Validation](../../docs/VALIDATION.md). A prototype, not a certified safety device.
