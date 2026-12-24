# Maintenance guide

For the technical team that changes or updates OneCam. Rules: one change at a time, on a branch, tested as described below, and tagged
before it goes to the workstation. Everything that determines the behaviour is in Git: the Workflow, the thresholds, the model, the
package versions and the settings.

## Configuration management

| File | Content | Notes |
|---|---|---|
| `configs/app.yaml` | camera, start confidence, model, timeouts | read at start |
| `configs/zones.yaml` | safety zone; `zones: []` means none, the whole picture is watched | written by **Save zone** and **Remove zone**. Without this file, the built-in default zone is used. Tracked by Git, so it shows as changed on every workstation |
| `workflows/onecam_unified.json` | the Workflow and all thresholds | read at start, sent with every request |
| `models/<name>/` | model packages | `weights.pth` in Git LFS |
| `requirements*.txt`, `deploy/edge/requirements.txt` | exact package versions | |

Keep the settings of a workstation on its own branch, so that an update does not overwrite them:

```powershell
git switch -c site/<name>
git add configs
git commit -m "Settings of <name>"
```

Tag the state that passed acceptance:

```powershell
git tag -a accepted-<date> -m "Accepted on <name>"
```

To update, close OneCam, then:

```powershell
git fetch origin
git merge origin/main
git lfs pull
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If `deploy/edge/requirements.txt` changed, also run its `pip install` in WSL2. Then run the regression tests and the
[acceptance test](VALIDATION.md#site-acceptance-test).

## Regression testing

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\ruff.exe check .
.venv\Scripts\python.exe -m pytest
```

These run without camera, server or network, in about two minutes. Do not use the computer heavily meanwhile: some tests check
timing. The tests in `tests/test_workflow.py` check the Workflow against a running server and are skipped without one. Start it in a
second window:

```powershell
wsl -e env ONECAM_IDLE_EXIT_S=0 bash deploy/edge/start_edge_server.sh
```

Run by change:

| Change | In addition to pytest |
|---|---|
| settings | [startup verification](DEPLOYMENT.md#startup-verification) |
| Workflow or thresholds | Workflow tests with the server, `evaluation.barcode_scenes`, `evaluation.box_stability`, acceptance test |
| model | the same, and `evaluation.evaluate` for every class |
| camera handling, sessions, launcher, packages | `python -m evaluation.launcher_check` and `python -m evaluation.runtime_benchmark` with OneCam closed; both use the real camera |

The evaluation scripts need the test images, which are not in the repository, in `ONECAM_DATA_DIR` in `.env`. `evaluate` works with any
labelled set in YOLO format (`images/`, `labels/`), so build one from the site and keep it as the reference:

```powershell
.venv\Scripts\python.exe -m evaluation.evaluate --model models/onecam-v4 --data <folder> --out <file>.json
```

Compare the result with the one of the accepted version. A change that improves one class and lowers another is a decision, not a pass.

## Workflow change

The file in the repository is what runs. Roboflow is only the editor.

1. For the visual editor, put `ROBOFLOW_API_KEY` and `ROBOFLOW_WORKSPACE` in `.env`, save the current file on Roboflow with
   `.venv\Scripts\python.exe deploy\sync_workflow.py --id <workflow document id>`, edit it there, and copy its JSON definition back into
   `workflows/onecam_unified.json`. Small changes can be made in the file directly.
2. Keep the inputs and outputs. The app reads `annotated`, `people`, `people_in_zone`, `cut_off_people_in_zone`, `zone_status`, `barcode_boxes`,
   `barcode_reads`, `frame_reads`, `hands`, `dirt_marks` and `dirt_sure`.
3. Run the Workflow tests and the evaluations above.

Thresholds are in the file: the factors of `continue_confidence`, `hand_confidence`, `mark_confidence` and `mark_continue_confidence`,
and the barcode value 0.05 in `detector` and `class_confidence` (change both). The meaning of each is in
[Architecture](ARCHITECTURE.md#confidence-per-class). The rules for showing barcode values are the defaults of `BarcodeTracker` in
`app/smoothing.py`.

`deploy/edge/code128.py` replaces one function of `zxingcpp` inside the server. After an update of `inference`, run
`tests/test_workflow.py`: `test_only_code_128_is_read` fails if the block no longer uses it.

## Model update

A new model must have the same five class names: `person`, `barcode`, `clean_hand`, `dirty_hand`, `dirt_mark`. Box colours follow the
alphabetical class order. Data preparation and training are described in [Dataset](DATASET.md#training).

1. Put the key in `.env` as `ROBOFLOW_API_KEY`, and set `model_id: <project>/<version>` in `configs/app.yaml`. Start OneCam once. The
   server downloads the model into `~/onecam-model-cache` in WSL2.
2. Make it a local package, so that it runs offline. In WSL2, in the OneCam folder:

   ```bash
   find ~/onecam-model-cache -name weights.pth -printf '%TY-%Tm-%Td %h\n' | sort | tail -1
   mkdir models/<name>
   cp <that folder>/{weights.pth,class_names.txt,inference_config.json,model_type.json} models/<name>/
   cp models/onecam-v4/model_config.json models/<name>/
   ```

   `model_config.json` is valid for another RF-DETR detection model in the torch format.
3. Set `model_id: models/<name>`, and remove the key from `.env`.
4. Leave `models/onecam-v4` in place. It is the rollback copy, and the start script checks that it is there.
5. Check the thresholds again on validation images: they were chosen for the scores of `onecam-v4`. Then run the tests for a model
   change, add a model card, and commit.

## Rollback

A model alone: set `model_id` back in `configs/app.yaml` and restart OneCam. Everything, with OneCam closed:

```powershell
git status --short
git switch --detach accepted-<date>
git lfs pull
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`git status` must be empty before the switch; commit or stash local changes first. Then repeat the startup verification.
`git switch site/<name>` returns to the newer state.

## Routine

| When | Task |
|---|---|
| Every shift | operator check: [Operation](OPERATION.md#at-the-start-of-a-shift) |
| After moving the camera or changing the light | redraw and test the zone, repeat the acceptance test |
| Monthly | clean the lens; repeat the barcode and hand parts of the acceptance test; look for repeated warnings in the log |
| Before NVIDIA, Windows or WSL2 updates | note the driver version, and schedule the acceptance test afterwards |

OneCam keeps no pictures, history or statistics, so there is nothing to archive. `runtime/logs/app.log` starts empty at every start.
