# Dataset, licences and training

No image dataset is redistributed here. The images were uploaded only to private Roboflow projects. The repository contains the
annotation records, photo credits, dataset manifests, preparation scripts, and three README screenshots.

## Sources and licences

| Source | Used for | Licence |
|---|---|---|
| [congestion_detection](https://universe.roboflow.com/uniqueidwarehouse-xcp0o/congestion_detection) v3 | people in warehouses | CC BY 4.0 |
| [hands-clfdp](https://universe.roboflow.com/faces-e24ww/hands-clfdp) v9 | clean hands; base images for painted dirt | CC BY 4.0 |
| [multiple-hands](https://universe.roboflow.com/hand-ht3to/multiple-hands-rkr2n) v11 | clean hands, close-up people; base images for painted dirt | CC BY 4.0 |
| [glasses-face-detection](https://universe.roboflow.com/m4n4m/glasses-face-detection) v1 | close-up people | CC BY 4.0 |
| Open Images V7 and Wikimedia Commons | dirty and clean hands, close-up people | per photo: [photo_credits.csv](../assets/photo_credits.csv) |
| Open Images V7 hand boxes (Google LLC) | starting boxes for the Open Images photos, then reviewed and extended | CC BY 4.0 |
| [VisA](https://github.com/amazon-science/spot-diff) (Zou et al., ECCV 2022), without the PCB categories | backgrounds for synthetic barcodes | CC BY 4.0 |
| RF-DETR Medium COCO checkpoint (Roboflow) | starting point for training; person labels. `models/onecam-v4` is this model, fine-tuned on the dataset below | [Apache 2.0](../models/onecam-v4/LICENSE) |

The Universe licences are the ones shown on the project pages (checked on 23 December 2026). Where the uploaders got their images was
not verified. The images of multiple-hands look like [HaGRID](https://github.com/hukenovs/hagrid) (Kapitanov et al.), which is
published under its own variant of CC BY-SA 4.0. If so, that licence applies to about 810 of the 4,487 images, and HaGRID is to be
credited. None of these images is in this repository; the crops are named `hagrid__` in `annotations/`.

Packages are installed, not redistributed, under their own licences: mainly Apache 2.0 (Roboflow Inference, OpenCV, requests), MIT
(FastAPI, supervision) and BSD (uvicorn, PyTorch, NumPy).

`photo_credits.csv` lists 1,058 photos with creator, licence, page and use. Photos were resized and some cropped, darkened or
blurred; bounding boxes were added.

Screenshots in `docs/img/`, with detections and interface added: `safety_zone.jpg` from congestion_detection (CC BY 4.0),
`dirty_hands.jpg` by Kyle Van Horn, [flickr.com/photos/kvh/3176077462](https://www.flickr.com/photos/kvh/3176077462) (CC BY 2.0),
`barcodes.jpg` from this repository's label sheet.

## Composition

| | Images | person | barcode | clean_hand | dirty_hand | dirt_mark |
|---|---|---|---|---|---|---|
| Training | 3,375 | 2,749 | 1,186 | 2,757 | 1,169 | 2,359 |
| Validation | 446 | 459 | 218 | 325 | 79 | 183 |
| Test, as evaluated | 705 | 601 | 249 | 598 | 165 | 403 |
| Reserved photos | 51 | | | 51 | 54 | 87 |

- The test split was enlarged from 666 to 705 images after training.
- The dataset version on Roboflow holds 3,373 of the 3,375 training images.
- A photographer belongs to one split, chosen by a hash of the name.
- Near-duplicates across splits were removed by perceptual hash; a barcode value belongs to one split.
- The reserved Wikimedia photos were never uploaded or used for training or tuning.

**Labelling rule for hands.** Dirty: foreign matter visible on the skin, from about 3% of the hand or several clear specks. Clean:
ordinary skin, including nail varnish, tattoos, henna, shadows and any skin tone. Photos with gloves or an undecidable hand were
left out. Each separate soiled region is one `dirt_mark`, at most six per hand.

**Who labelled.** The real hand photos, the close-ups and the reserved photos were labelled by an AI assistant that viewed each image
and applied this rule. Human annotators did not label them or check them independently.

## Annotation records

`annotations/` holds the original labels and the manifests, without images. Every photo carries its creator, licence and page.

| File | Content |
|---|---|
| `hand_photos.json` | 1,109 individually labelled photos: `[class, left, top, width, height]`, relative to the image |
| `hand_photos_added_to_test.json` | 154 more, used only for the enlarged test split |
| `closeups.json` | 437 close-ups: source image, crop window in pixels, degradation, YOLO labels |
| `reserved_photos.json` | the 51 reserved photos with YOLO labels |
| `dataset_manifest.csv` | SHA-256 of each of the 4,487 images and labels that the model was trained and first tested on |
| `test_split_manifest.csv` | the same for the 705 test images behind the published figures |

Classes: 0 `person`, 1 `barcode`, 2 `clean_hand`, 3 `dirty_hand`, 4 `dirt_mark`. The other labels come from the source datasets or
from the generators, so the scripts below recreate them.

## Preparation

Install `requirements-dev.txt` and set `ONECAM_DATA_DIR` in `.env`. Inside that folder:

| Folder | Content |
|---|---|
| `sources/warehouse_people`, `sources/hands_webcam`, `sources/hands_people` | COCO exports of congestion_detection, hands-clfdp and multiple-hands |
| `backgrounds/VisA-other` | VisA without the PCB categories |
| `real_hands` | `images/<name>.jpg` from the pages in `hand_photos.json`, and that file as `photos.json` |
| `closeups` | the crops of `closeups.json`, in `<split>/images` and `<split>/labels` |
| `real_val/images` | the reserved photos; used only to remove their near-duplicates |

The first two scripts need a running Inference server.

```powershell
python -m training.prepare_people
python -m training.prepare_hands
python -m training.paint_dirt
python -m training.barcodes.generate
python -m training.barcodes.generate_large
python -m training.build_dataset --out <folder>
python -m training.manifest --data <folder> --check annotations/dataset_manifest.csv
```

The scripts are seeded. Run on the original inputs, they reproduce all 4,487 images and labels byte for byte. Photos downloaded
again are not the same bytes, because the originals were resized, and some may have been deleted by their owners. `closeups` was
partly degraded with blur and noise that no script here repeats. In those cases the manifest lists the differences, and a newly
trained model will score somewhat differently. Engineers with workspace access can export the finished dataset version instead.

`python -m training.barcodes.make_sheets` draws the printable label sheets.

## Upload

```powershell
python -m training.upload_dataset --data <folder> --dry-run              # offline: checks every image and label
python -m training.upload_dataset --data <folder> --project <project id> # writes to Roboflow
```

The upload needs `roboflow==1.7.5` in a separate environment, an API key that may write to the project, and an object-detection
project. It continues where it stopped, and exits with an error if a file failed.

## Training

This step uses Roboflow credits. RF-DETR Medium at 576x576 on Roboflow, from the COCO checkpoint, with online augmentation (flip, affine, brightness, saturation,
exposure, blur, greyscale).

1. Generate a dataset version with auto-orient only: no resize and no augmentation.
2. Start a training with `model_type` and `train_recipe` from [`training/recipe.json`](../training/recipe.json).
3. Set the new model as `inference.workflow_inputs.model_id` in `configs/app.yaml` and your key in `.env`. The local server
   downloads the model on the first request.
4. Score it, with the server running: `python -m evaluation.evaluate --model <model id> --data <folder>/test --out <file>.json`.

The recorded run stopped early after 12 of 18 epochs (30 minutes): validation mAP50 83.2, precision 85.5, recall 80.6
([`results/training.json`](../results/training.json)).
