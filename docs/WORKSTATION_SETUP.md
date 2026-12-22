# Running CropAcre on the lab workstation (Windows, RTX 5070)

This guide moves CropAcre from the development laptop to the lab workstation, which is
controlled from the laptop over Remote Desktop. One script does the setup:
[`scripts/setup_workstation.ps1`](../scripts/setup_workstation.ps1).

## What the script does

| Step | What happens |
|---|---|
| 1. Checks | Python 3.12 (64-bit), Git, NVIDIA driver and GPU. Lists every missing item at once and changes nothing until all are present. |
| 2. `.venv` | Creates a virtual environment in the repository folder with Python 3.12. |
| 3. Packages | Installs PyTorch **with CUDA** first, then `requirements.txt`. |
| 4. GPU check | Runs a matrix multiply on the GPU and confirms the TempCNN picks `cuda`. Stops with a clear message if not. |
| 5. Data | Unpacks the copied `data_cache`, `runs` and local `configs` (only if you pass `-DataDir`; checks the SHA-256 first and never overwrites existing files). |
| 6. Tests | `python -m pytest tests -q` (21 tests). |
| 7. Dashboard | Starts Streamlit on `0.0.0.0:8501`, so it can be opened on the workstation and from other computers on the network. |

Running it again is safe: finished steps are detected and skipped.

### Why Python 3.12 and which CUDA build

- The laptop uses Python 3.14. On the workstation, Python 3.12 is used because CUDA builds of
  PyTorch and binary wheels of every requirement are published for it. All 94 packages in
  `requirements.txt` were checked to install on Python 3.12 / Windows from binary wheels
  (numpy 2.5, pandas 3.1, scikit-learn 1.10, lightgbm 4.7, rasterio 1.5, geopandas 1.2,
  streamlit 1.69, ...).
- The RTX 5070 is a Blackwell GPU (compute capability 12.0, `sm_120`). Only PyTorch builds
  for CUDA 12.8 or newer contain kernels for it. The script picks the build from the driver:

  | NVIDIA driver | PyTorch index used | Notes |
  |---|---|---|
  | 580 or newer | `cu130` (CUDA 13.0) | default; newest torch for Python 3.12 on this index is 2.14.1 |
  | 570 to 579 | `cu128` (CUDA 12.8) | works, older torch (2.11) |
  | older than 570 | — | the script stops: update the driver first |

  Force a choice with `-CudaIndex cu130`, `cu128` or `cpu`.

## Step by step

### 1. On the laptop: the data copies (already made)

`data_cache/` (survey data and trained crop-type models) and `runs/` (the mapped areas) are not
in Git. They are zipped in `D:\CropAcre_transfer\`:

| File | Size | Contents |
|---|---|---|
| `cropacre_data_cache.zip` | 218 MB | ADB survey tensors, FTW / AlphaEarth indexes, trained crop-type models |
| `cropacre_runs.zip` | 397 MB | the five mapped areas (demo 2025 and 2026, Bharyionwala, cluster 1 and 2) |
| `cropacre_configs_local.zip` | 2 KB | the three area configs made with the *New area* page (not in Git) |
| `SHA256SUMS.txt` | — | checksums; the setup script verifies them |

Without them the workstation still works, but the first run downloads the survey data and the
imagery again, which is slow on the university link.

To remake the zips after new runs, zip the two folders from the repository root so that the
paths inside start with `data_cache/` and `runs/`.

### 2. Copy the zips to the workstation

Any of these works:

- **Remote Desktop drive sharing:** in *Remote Desktop Connection* → *Show Options* →
  *Local Resources* → *More...* → tick drive **D:**. In the session, open
  `\\tsclient\D\CropAcre_transfer` in File Explorer and copy the folder to, for example,
  `D:\CropAcre_transfer` on the workstation.
- A USB drive or a shared network folder.

### 3. Install the prerequisites (once)

In a PowerShell window on the workstation:

```powershell
winget install -e --id Python.Python.3.12
winget install -e --id Git.Git
```

Install the latest NVIDIA driver (580 or newer) with the NVIDIA App or from nvidia.com, then
reboot. Check with `nvidia-smi`: it should list the RTX 5070.

### 4. Get the code

```powershell
cd D:\
git clone -b prototype-v1 https://github.com/shariqkhan256/FYP-CS-05-Cluster-Level-Crop-Acreage-and-Boundary-Detection-for-Suppy-Forecasting-.git CropAcre
cd CropAcre
```

The repository is on GitHub; if it is private, Git asks you to sign in to GitHub in a browser
window the first time.

### 5. Run the setup

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_workstation.ps1 -DataDir D:\CropAcre_transfer
```

The first run downloads over 2 GB (the PyTorch CUDA wheel alone is 2.0 GB, plus the other
packages), so its duration depends mostly on the network. At the end it prints the dashboard addresses and keeps running; **Ctrl+C** stops the
dashboard.

Options:

| Option | Use |
|---|---|
| `-CheckOnly` | only check the prerequisites; change nothing |
| `-DataDir <folder>` | unpack the zips from this folder |
| `-CudaIndex cu130\|cu128\|cpu` | override the PyTorch build |
| `-Python <path>` | use this Python 3.12 instead of `py -3.12` |
| `-RecreateVenv` | delete and rebuild `.venv` (e.g. it was made with another Python) |
| `-SkipTests` | skip the tests |
| `-NoDashboard` | set up only; do not start the dashboard |
| `-Port 8502` | use another port |
| `-OpenFirewall` | add an inbound firewall rule for the port (Domain and Private networks only); needs an Administrator PowerShell |

Later, to just start the dashboard:

```powershell
cd D:\CropAcre
.venv\Scripts\python -m streamlit run app\streamlit_app.py --server.address 0.0.0.0 --server.port 8501
```

## Opening the dashboard

- **Inside the Remote Desktop session:** open `http://localhost:8501` in the workstation's
  browser. This always works.
- **Directly from the laptop's browser:** `http://<workstation-IP>:8501` (the script prints the
  IP). This needs the laptop and workstation on the same network and the firewall rule
  (`-OpenFirewall` in an Administrator PowerShell, once).

**Security:** the dashboard has no sign-in. Anyone who can reach the port can see the results
and start runs. Use it only on the lab or university network and never forward the port to
the internet. Sign-in is planned for the VGreen deployment (SRS NFR-12).

### Keeping it running after you leave

Close the Remote Desktop window (this *disconnects*). Do **not** choose *Sign out*: signing out
ends the session and stops the dashboard and any running pipeline. The workstation must also
not go to sleep while a run is in progress (Windows *Power & sleep* settings).

## What runs on the GPU

| Part | Device |
|---|---|
| TempCNN crop-type networks (training and prediction) | **GPU** when available |
| LightGBM, field boundaries, composites, area estimate, dashboard | CPU |
| Downloads from Earth Search / AWS | network |

`cropacre/crop/croptype.py` chooses the device in `tempcnn_device()`:

- default (`CROPACRE_DEVICE` unset or `auto`): the GPU if PyTorch can run a kernel on it,
  otherwise the CPU (with a message), so a wrong PyTorch build never crashes a run;
- `CROPACRE_DEVICE=cpu`: always the CPU;
- `CROPACRE_DEVICE=cuda`: the GPU, or an error if PyTorch cannot see one.

The pipeline log says where each network was trained, for example
`TempCNN 1/2 trained on 59190 fields (GPU NVIDIA GeForce RTX 5070)`.

The trained crop-type models are cached in `data_cache/models/` and reused, so with the copied
`data_cache` an ordinary run does **not** retrain them. The GPU is used when models are
(re)trained: a fresh `data_cache`, training on VGreen labels, or the evaluation scripts
(`scripts/croptype_evaluate.py`). To retrain on the GPU, move the `croptype_*.joblib` files
out of `data_cache/models/`. GPU training time has not been measured yet; record it in
`docs/research/CROP_IDENTIFICATION.md` after the first run.

Runs started from the dashboard's *New area* page use the same Python as the dashboard
(`.venv`), so they use the GPU too.

## Updating

```powershell
cd D:\CropAcre
git pull
powershell -ExecutionPolicy Bypass -File scripts\setup_workstation.ps1
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `running scripts is disabled on this system` | start it with `powershell -ExecutionPolicy Bypass -File ...` as shown |
| `Python 3.12 (64-bit) not found` | `winget install -e --id Python.Python.3.12`, open a new PowerShell window, run again |
| `.venv already exists with Python 3.x` | run again with `-RecreateVenv` |
| `no kernel image is available for execution on the device` or the GPU check fails | PyTorch was installed without RTX 50-series support: update the driver to 580+, then run with `-CudaIndex cu130` |
| `nvidia-smi` works but `cuda available: False` | the CPU-only PyTorch is installed; run the script again (it replaces a non-CUDA build) |
| `nvidia-smi` fails inside Remote Desktop | reinstall the driver and reboot; CUDA itself works over Remote Desktop on Windows 10/11 |
| pip cannot download (SSL or timeout) on the university network | set the proxy first: `$env:HTTPS_PROXY = "http://<proxy>:<port>"` |
| `port 8501 is already in use` | the dashboard is already running, or use `-Port 8502` |
| the laptop cannot open `http://<IP>:8501` | open it inside Remote Desktop instead, or add the firewall rule (`-OpenFirewall` as Administrator); both computers must be on the same network |
