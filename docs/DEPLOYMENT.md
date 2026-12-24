# Deployment guide

For the engineer who installs OneCam on a workstation. Allow about an hour, most of it downloads. An internet connection is needed for
the installation only.

## Requirements

| Item | Requirement | Reference system |
|---|---|---|
| Computer | Windows 11, 64-bit, hardware virtualisation enabled in the BIOS | laptop, 16 GB RAM |
| GPU | NVIDIA, 4 GB memory, driver with CUDA 13 support | GTX 1650 4 GB, driver 621.14 |
| WSL2 | Ubuntu 24.04 as the **default** distribution, Python 3.12 | Ubuntu 24.04.5 |
| Disk | 10 GB inside WSL2, 1 GB on Windows | |
| Windows software | Python 3.11, Git with Git LFS (included in Git for Windows), Chrome or another current browser | Python 3.11.9 |
| Camera | USB, delivers MJPG at 1280x720 and at least 15 frames per second | Logitech Brio 105 |

No Roboflow account, API key or licence server is needed. Ports 8600 (page) and 9001 (inference) must be free. Both listen on
127.0.0.1 only; do not open them in a firewall.

**Camera position.** The safety zone needs the floor area and the feet of people in view. Barcodes need the label near the camera: the
narrowest bar must be 2 pixels wide, which a 92 mm label from the sheet reaches at up to about 35 cm and a 190 mm label at up to about
80 cm. Mount the camera firmly, because the zone is stored in picture coordinates. Avoid backlight and reflections on glossy labels.

## Installation

1. If WSL2 is missing, run this in PowerShell as administrator, restart, and create the Ubuntu user when asked.

   ```powershell
   wsl --install -d Ubuntu-24.04
   ```

2. Check that Ubuntu is the default (marked `*`, version 2) and sees the GPU. Do not install an NVIDIA driver inside Ubuntu; it uses
   the Windows driver.

   ```powershell
   wsl -l -v
   wsl nvidia-smi
   ```

3. Get OneCam, on a local drive.

   ```powershell
   git lfs install
   git clone https://github.com/SravanA0107/OneCam.git
   cd OneCam
   (Get-FileHash models\onecam-v4\weights.pth).Hash
   ```

   The hash must be `47F8AF5DB0A8287E782A16FF606C99DF48AF1ECCC33150F9D0386F6CA0326E65`. If it differs, run `git lfs pull`.

4. Install the app, in the same window.

   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

5. Install the Inference server (about 8 GB). Type `wsl` in the same window, then:

   ```bash
   sudo apt update && sudo apt install -y python3-venv libgl1 libglib2.0-0t64
   python3 -m venv ~/onecam-inference
   ~/onecam-inference/bin/pip install -r deploy/edge/requirements.txt
   ~/onecam-inference/bin/python -c "import torch; print(torch.cuda.is_available())"
   exit
   ```

   The last check must print `True`.

## Configuration

Settings are in `configs/app.yaml`. They are read when the app starts.

| Setting | Default | Change it when |
|---|---|---|
| `camera.index` | 1 | the wrong camera opens: 0 is usually the built-in one or the only one, 1 the first USB camera |
| `camera.fps` | 15 | rarely; more costs CPU, because fewer than 10 frames per second are analysed |
| `inference.confidence` | 0.7 | the site needs another start value for the slider |
| `inference.workflow_inputs.model_id` | `models/onecam-v4` | a new model is installed, see [Maintenance](MAINTENANCE.md#model-update) |
| `inference.workflow_inputs.disable_events` | true | safety alerts should go to Roboflow Vision Events. This sends pictures to Roboflow and needs an API key |
| `session.*` | 8, 3, 5, 60 s | rarely; how fast the camera and the app stop after the page is gone |
| `server.port` | 8600 | the port is taken |

Leave `server.host` at 127.0.0.1. The page has no login.

The zone is in `configs/zones.yaml` and is normally drawn or removed on the page. An `.env` file is not needed for operation.

## Startup verification

1. Double-click `Start_OneCam.bat`. The page opens and shows "Camera is off".
2. Press **Start camera**. The camera light comes on, and within a minute both dots at the top are green.
3. Check the state in PowerShell while it runs:

   ```powershell
   $s = Invoke-RestMethod http://127.0.0.1:8600/api/state
   $s.live; $s.inference.fps; $s.inference.models; $s.camera
   ```

   Expected: `True`, about 6 to 9, `models/onecam-v4`, and `CONNECTED` with 15 frames per second or more (some cameras
   ignore the requested rate).
4. Draw the safety zone, then do the [acceptance test](VALIDATION.md#site-acceptance-test).
5. Close the tab. After 15 seconds the camera light is off, and this prints nothing:

   ```powershell
   Get-NetTCPConnection -LocalPort 8600,9001 -State Listen -ErrorAction SilentlyContinue
   ```

For operators, put a shortcut to `Start_OneCam.bat` on the desktop. OneCam needs a logged-in user; it is not a Windows service.

**Removal:** delete the `OneCam` folder, and in WSL2 `~/onecam-inference`, `~/onecam-edge` and `~/onecam-model-cache`.
