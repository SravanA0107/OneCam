# Troubleshooting

For maintenance engineers. Commands run in PowerShell in the OneCam folder.

## First look

1. While the page is open:

   ```powershell
   $s = Invoke-RestMethod http://127.0.0.1:8600/api/state
   $s.camera; $s.inference
   ```

   `inference.error` holds the last error, `inference.server.reachable` tells whether the server answers.
2. The log of the app and the Inference server since the last start. Copy it before you start OneCam again, because a start empties it.

   ```powershell
   Get-Content runtime\logs\app.log -Tail 40
   ```

3. If the cause is not clear, close the tab, wait 15 seconds and start again. That releases the camera and the GPU completely.

## Start and page

| Symptom | Probable cause | Check and fix |
|---|---|---|
| "OneCam is not installed yet" | `.venv` is missing | [Deployment](DEPLOYMENT.md#installation), step 4 |
| "... is used by another program" | another program uses port 8600 | `Get-Process -Id (Get-NetTCPConnection -LocalPort 8600 -State Listen).OwningProcess`. Close it, or change `server.port` |
| "OneCam ended while starting" with a traceback | a mistake in `configs/app.yaml` or `configs/zones.yaml`, or a missing package | the last line names the cause. `git diff configs` shows recent changes |
| ONECAM IS NOT RUNNING | the app ended, for example after the page was suspended | start `Start_OneCam.bat` again |
| "It was turned off because no OneCam page was open" | the page did not report for 8 s: closed, crashed, or the computer slept | press Start camera. Disable sleep on the workstation |

## Camera

| Symptom | Probable cause | Check and fix |
|---|---|---|
| CAMERA RECONNECTING, never a picture | wrong index, unplugged, or in use by another program (Teams, Camera app) | close other programs and replug. List the cameras as below, then set `camera.index` |
| Start fails with "the camera driver is still busy" | the previous session is still closing the device | wait 10 seconds. If it stays, replug the camera |
| Picture, but about 5 frames per second at the camera | the camera sends uncompressed video | `$s.camera.fps` must be 15 or more. Use a USB port on the computer, not a hub, and a camera with MJPG at 1280x720 |
| Blocked by Windows | privacy setting | Settings > Privacy & security > Camera > let desktop apps access the camera |

List the cameras (each one lights up briefly; OneCam must be stopped):

```powershell
.venv\Scripts\python.exe -c "import cv2; [print(i, cv2.VideoCapture(i, cv2.CAP_DSHOW).read()[0]) for i in range(4)]"
```

## Inference server and GPU

To see the server's messages directly, stop OneCam and start the server by hand. Ctrl+C ends it.

```powershell
wsl -e env ONECAM_IDLE_EXIT_S=0 bash deploy/edge/start_edge_server.sh
```

It is ready when `Invoke-RestMethod http://127.0.0.1:9001/info` answers in a second window. Deprecation warnings, the notice about a
newer `inference` version and the notice about missing authentication are normal. Do not upgrade packages because of them.

| Symptom | Probable cause | Check and fix |
|---|---|---|
| INFERENCE SERVER FAILED, RETRYING | the server ends right after its start | read the log. Usual causes are the next three rows |
| Log: "weights.pth is missing or only a Git LFS pointer" | the clone has no LFS files | `git lfs pull`, then compare the hash in [Deployment](DEPLOYMENT.md#installation), step 3 |
| Log: "onecam-inference/bin/uvicorn: No such file" | the server environment is missing, or another WSL2 distribution is the default | `wsl -l -v`; `wsl --set-default Ubuntu-24.04`; otherwise Deployment, step 5 |
| Error "WSL2 is not available" | WSL2 is not installed or does not start | `wsl --status`, then `wsl --shutdown` and try again |
| Log: "address already in use" | another server uses port 9001 | `Get-NetTCPConnection -LocalPort 9001 -State Listen`. End that server |
| `torch.cuda.is_available()` is `False`, or fewer than 2 frames per second | the GPU is not visible in WSL2 | `wsl nvidia-smi`. Update the Windows driver, then `wsl --shutdown` |
| Log: "CUDA out of memory" | other programs use the GPU | `nvidia-smi` must show about 1 GB free before the start. Close them |
| INFERENCE OFFLINE for a few seconds, then normal | the server crashed and was restarted | no action for a single event; recovery takes about half a minute. If it repeats, keep the log and update the NVIDIA driver |
| INFERENCE OFFLINE, log: "workflow HTTP 4xx/5xx" | an edited Workflow, or a wrong `model_id` | the message names the step. `git diff workflows configs`, then [roll back](MAINTENANCE.md#rollback) |
| Slower than 5 frames per second | another program loads the CPU or GPU, or the laptop runs on battery | Task Manager and `nvidia-smi`; connect power |

## Detection

| Symptom | Probable cause | Fix |
|---|---|---|
| No alert although a person is in the zone | the feet are outside the polygon, the camera was moved, or the person is not detected | is there a blue box? If yes, redraw the zone. If no, lower the confidence one step or improve the light |
| Alert for everybody in view, and "Watching the whole picture" at the bottom | the zone was removed. It stays removed after a restart | press **Draw zone**. The shipped zone comes back with `git restore configs/zones.yaml` and a restart, if it was not committed otherwise |
| "The zone points are on one line", or "at least 3 points" | such a zone could never contain anybody | add a corner that is not on the line, then save |
| The zone cannot be saved or removed | `configs/zones.yaml` is read-only or the disk is full. The previous zone is still active | the message names the cause |
| Alert without a person | an object is taken for a person | raise the confidence, or move the object |
| A background object is shown as a hand | the model scores it above the slider | raise the confidence one step, or cover the object |
| Hands are missed | the score is below the slider: dim light, blur, gloves, very close or partly hidden hands | more light, or lower the confidence one step |
| A dirty hand is shown as CLEAN | small or faint dirt; a known limit, see [Validation](VALIDATION.md#clean-or-dirty-per-hand) | lower the confidence. If the site needs it reliably, the model must be trained with pictures from the site |
| A clean hand is shown as DIRTY | dark or dim picture, henna, strong shadows | more light, or raise the confidence |

## Barcodes

The slider has no effect here. Go through these in order:

1. **Type.** Only Code 128 is read. EAN, Code 39 and QR codes never give a value.
2. **Size.** Move the label closer until the bars fill about a third of the picture width.
3. **Sharpness.** Hold it still. The reference camera has a fixed focus, so a label very close to it is blurred: use a larger label instead.
4. **Light.** No reflection on the bars, no dim corner. Print on matte paper at 100% size, with the white margin left and right.
5. **Known good label.** Print `assets/barcodes/onecam_demo_sheet.pdf` and try `PALLET-00251`. If that works, the label is the problem.

| What the page shows | Meaning |
|---|---|
| a box and UNREADABLE | the label was found, the bars are too narrow, blurred or covered: steps 2 to 4 |
| no box | neither the detector nor the decoder found it: steps 1 and 2 |
| the value flickers | read in only some frames: steps 2 to 4 |
| a wrong value | rare but possible, see [Validation](VALIDATION.md#limitations). Note the label and the shown value, and report it |
