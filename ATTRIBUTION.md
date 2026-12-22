# Attribution

No dataset is redistributed here, only the two photos in the README screenshots. Images used for training were uploaded
only to a private Roboflow project. Datasets, model weights and camera footage stay out of git.

| Source | Used for | Licence |
|---|---|---|
| [congestion_detection](https://universe.roboflow.com/uniqueidwarehouse-xcp0o/congestion_detection) v3 | people in warehouses | CC BY 4.0 |
| [hands-clfdp](https://universe.roboflow.com/faces-e24ww/hands-clfdp) v9, [multiple-hands](https://universe.roboflow.com/hand-ht3to/multiple-hands-rkr2n) v11 | clean hands; base images for painted dirt | CC BY 4.0 |
| Open Images V7 and Wikimedia Commons | dirty and clean hands, close-up people | per photo: [training_photo_credits.csv](assets/training_photo_credits.csv) |
| Wikimedia Commons, reserved set | evaluation only, never trained on | per photo: [reserved_photo_credits.md](assets/reserved_photo_credits.md) |
| [VisA](https://github.com/amazon-science/spot-diff) (Zou et al., ECCV 2022), non-PCB categories | backgrounds for synthetic barcodes | CC BY 4.0 |
| RF-DETR COCO checkpoint (Roboflow) | starting point for fine-tuning | Apache 2.0 |

Screenshots in `docs/img/`, with detections and interface added:

- `safety_zone.jpg`: photo from congestion_detection (above), CC BY 4.0, stretched to 16:9.
- `dirty_hands.jpg`: photo by Kyle Van Horn, [flickr.com/photos/kvh/3176077462](https://www.flickr.com/photos/kvh/3176077462), CC BY 2.0.
