<#
.SYNOPSIS
    Set up CropAcre on a Windows workstation with an NVIDIA RTX 50-series GPU (e.g. RTX 5070)
    and start the dashboard. Safe to run again: finished steps are checked and skipped.

.DESCRIPTION
    1. Checks Python 3.12 (64-bit), Git and the NVIDIA driver.
    2. Creates .venv with Python 3.12 (in the repository folder).
    3. Installs PyTorch with CUDA (cu130 for driver 580+, cu128 for driver 570-579; both
       include kernels for the RTX 5070, compute capability 12.0), then requirements.txt.
    4. Checks that PyTorch runs on the GPU and that the TempCNN picks the GPU.
    5. Unpacks data_cache / runs / configs zips if -DataDir is given and the folders are missing.
    6. Runs the tests.
    7. Starts the dashboard on 0.0.0.0:<Port> (reachable from other computers on the network).

    Full guide: docs\WORKSTATION_SETUP.md

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\setup_workstation.ps1 -DataDir D:\CropAcre_transfer
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\setup_workstation.ps1 -CheckOnly
#>
[CmdletBinding()]
param(
    # Python 3.12 executable. Default: the "py -3.12" launcher, then "python" on PATH.
    [string]$Python = "",
    # PyTorch wheel index: auto | cu130 | cu128 | cpu. "auto" picks from the driver version.
    [ValidateSet("auto", "cu130", "cu128", "cpu")]
    [string]$CudaIndex = "auto",
    # Folder with cropacre_data_cache.zip, cropacre_runs.zip, cropacre_configs_local.zip.
    [string]$DataDir = "",
    [int]$Port = 8501,
    # Only check the prerequisites, change nothing.
    [switch]$CheckOnly,
    # Delete and recreate .venv (needed if it was made with another Python version).
    [switch]$RecreateVenv,
    [switch]$SkipTests,
    [switch]$NoDashboard,
    # Add an inbound Windows Firewall rule for the dashboard port (Domain and Private
    # networks only). Needs an Administrator PowerShell.
    [switch]$OpenFirewall
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo
$VenvPy = Join-Path $Repo ".venv\Scripts\python.exe"

function Write-Step([string]$msg) { Write-Host ""; Write-Host "==> $msg" -ForegroundColor Cyan }
function Write-Ok([string]$msg) { Write-Host "    OK  $msg" -ForegroundColor Green }
function Write-Warn2([string]$msg) { Write-Host "    !   $msg" -ForegroundColor Yellow }
function Stop-Setup([string]$msg) {
    Write-Host ""
    Write-Host "SETUP STOPPED: $msg" -ForegroundColor Red
    exit 1
}
# Run a native program and stop if it fails (PowerShell 5.1 does not do this by itself).
function Invoke-Checked([string]$exe, [string[]]$arguments, [string]$what) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { Stop-Setup "$what failed (exit code $LASTEXITCODE)." }
}

# ------------------------------------------------------------------ 1. prerequisites
Write-Step "Checking prerequisites"
$problems = @()

# Python 3.12, 64-bit
$PyExe = $null
$candidates = @()
if ($Python) { $candidates += , @($Python) }
else {
    if (Get-Command py -ErrorAction SilentlyContinue) { $candidates += , @("py", "-3.12") }
    if (Get-Command python -ErrorAction SilentlyContinue) { $candidates += , @("python") }
}
foreach ($c in $candidates) {
    $exe = $c[0]; $pre = @($c | Select-Object -Skip 1)
    try {
        $info = & $exe @pre -c "import sys, struct; print('%d.%d %d %s' % (sys.version_info[0], sys.version_info[1], struct.calcsize('P') * 8, sys.executable))" 2>$null
    } catch { $info = $null }
    if ($LASTEXITCODE -eq 0 -and $info) {
        $parts = "$info".Trim().Split(" ", 3)
        if ($parts[0] -eq "3.12" -and $parts[1] -eq "64") { $PyExe = $parts[2]; break }
    }
}
if ($PyExe) { Write-Ok "Python 3.12 (64-bit): $PyExe" }
else {
    $problems += "Python 3.12 (64-bit) not found. Install it with:  winget install -e --id Python.Python.3.12   (or pass -Python C:\path\to\python.exe)"
}

# Git
$git = Get-Command git -ErrorAction SilentlyContinue
if ($git) { Write-Ok ((& git --version) + " ($($git.Source))") }
else { $problems += "Git not found. Install it with:  winget install -e --id Git.Git" }

# NVIDIA driver and GPU
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
$driverMajor = 0
if ($smi) {
    try { $q = & nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader 2>$null }
    catch { $q = $null }
    if ($q) {
        $first = @($q)[0]
        $f = $first.Split(",") | ForEach-Object { $_.Trim() }
        $driverMajor = [int]($f[1].Split(".")[0])
        Write-Ok "GPU: $($f[0]), driver $($f[1]), $($f[2]), compute capability $($f[3])"
        if ($f[0] -notmatch "RTX 50") { Write-Warn2 "This is not an RTX 50-series GPU; the CUDA builds below still support it." }
        if ($driverMajor -lt 570 -and $CudaIndex -ne "cpu") {
            $problems += "NVIDIA driver $($f[1]) is too old for an RTX 50-series GPU with CUDA 12.8+. Install driver 580 or newer (NVIDIA App or nvidia.com/drivers)."
        }
    } else {
        $problems += "nvidia-smi is installed but cannot read the GPU. Reinstall the NVIDIA driver, then reboot."
    }
} elseif ($CudaIndex -ne "cpu") {
    $problems += "nvidia-smi not found: no NVIDIA driver. Install the latest Game Ready or Studio driver (580+), or run with -CudaIndex cpu."
}

if ($CudaIndex -eq "auto") {
    if ($driverMajor -ge 580) { $CudaIndex = "cu130" }
    elseif ($driverMajor -ge 570) { $CudaIndex = "cu128" }
    else { $CudaIndex = "cu130" }
}
Write-Ok "PyTorch wheel index: $CudaIndex"

if ($problems.Count -gt 0) {
    Write-Host ""
    foreach ($p in $problems) { Write-Host "  X $p" -ForegroundColor Red }
    Stop-Setup "fix the items above, then run this script again."
}
if ($CheckOnly) { Write-Host ""; Write-Host "All prerequisites are in place (-CheckOnly: nothing was changed)." -ForegroundColor Green; exit 0 }

# ------------------------------------------------------------------ 2. virtual environment
Write-Step "Creating the virtual environment (.venv, Python 3.12)"
if (Test-Path $VenvPy) {
    $vv = (& $VenvPy -c "import sys; print('%d.%d' % sys.version_info[:2])").Trim()
    if ($vv -ne "3.12") {
        if ($RecreateVenv) {
            Write-Warn2 ".venv uses Python $vv; recreating it"
            Remove-Item -Recurse -Force (Join-Path $Repo ".venv")
        } else {
            Stop-Setup ".venv already exists with Python $vv. Run again with -RecreateVenv to rebuild it with 3.12."
        }
    } elseif ($RecreateVenv) {
        Remove-Item -Recurse -Force (Join-Path $Repo ".venv")
    }
}
if (-not (Test-Path $VenvPy)) { Invoke-Checked $PyExe @("-m", "venv", ".venv") "Creating .venv" }
Write-Ok ".venv ready: $VenvPy"
Invoke-Checked $VenvPy @("-m", "pip", "install", "--upgrade", "pip", "--quiet") "Upgrading pip"

# ------------------------------------------------------------------ 3. packages
Write-Step "Installing PyTorch ($CudaIndex)"
$torchUrl = "https://download.pytorch.org/whl/$CudaIndex"
$hasTorch = & $VenvPy -c "import importlib.util as u; print(int(u.find_spec('torch') is not None))"
$torchOk = $false
if ("$hasTorch".Trim() -eq "1") {
    $tv = (& $VenvPy -c "import torch; print(torch.__version__)").Trim()
    if ($CudaIndex -eq "cpu" -or $tv -match "\+$CudaIndex$") { $torchOk = $true; Write-Ok "PyTorch $tv already installed" }
    else { Write-Warn2 "PyTorch $tv is not the $CudaIndex build; replacing it" }
}
if (-not $torchOk) {
    if ("$hasTorch".Trim() -eq "1") { Invoke-Checked $VenvPy @("-m", "pip", "uninstall", "-y", "torch") "Removing the old PyTorch" }
    Invoke-Checked $VenvPy @("-m", "pip", "install", "torch", "--index-url", $torchUrl) "Installing PyTorch from $torchUrl"
}

Write-Step "Installing requirements.txt"
Invoke-Checked $VenvPy @("-m", "pip", "install", "-r", "requirements.txt") "Installing requirements.txt"

# ------------------------------------------------------------------ 4. GPU check
Write-Step "Checking that PyTorch and the TempCNN use the GPU"
$gpuCheck = @'
import sys
sys.path.insert(0, sys.argv[1])          # the repository, so cropacre can be imported
import torch
print(f"    torch {torch.__version__}, CUDA runtime {torch.version.cuda}, cuda available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    sys.exit(3)
cap = torch.cuda.get_device_capability(0)
print(f"    device: {torch.cuda.get_device_name(0)}, compute capability {cap[0]}.{cap[1]}")
print(f"    kernels in this build: {' '.join(torch.cuda.get_arch_list())}")
x = torch.randn(2048, 2048, device="cuda")
print(f"    matmul on GPU ok: {float((x @ x).abs().mean()):.2f}")
from cropacre.crop.croptype import tempcnn_device
d = tempcnn_device(torch)
print(f"    TempCNN device: {d}")
sys.exit(0 if d == "cuda" else 4)
'@
if ($CudaIndex -eq "cpu") {
    Write-Warn2 "CPU-only PyTorch requested: the TempCNN will train on the CPU."
} else {
    # PowerShell 5.1 mangles double quotes in native arguments, so the check runs from a file.
    $checkFile = Join-Path $env:TEMP "cropacre_gpu_check.py"
    Set-Content -Path $checkFile -Value $gpuCheck -Encoding ASCII
    & $VenvPy $checkFile $Repo
    $gpuExit = $LASTEXITCODE
    Remove-Item $checkFile -ErrorAction SilentlyContinue
    if ($gpuExit -ne 0) {
        Stop-Setup "PyTorch cannot use the GPU (exit $gpuExit). See 'Troubleshooting' in docs\WORKSTATION_SETUP.md."
    }
    Write-Ok "TempCNN will train on the GPU"
}

# ------------------------------------------------------------------ 5. data
Write-Step "Data folders (data_cache, runs, configs)"
if ($DataDir) {
    if (-not (Test-Path $DataDir)) { Stop-Setup "-DataDir '$DataDir' does not exist." }
    # extracts every file that does not exist yet (never overwrites)
    $unzip = 'import os, sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); [z.extract(m, sys.argv[2]) for m in z.namelist() if not os.path.exists(os.path.join(sys.argv[2], m))]'
    $sums = Join-Path $DataDir "SHA256SUMS.txt"
    foreach ($pair in @(@("cropacre_data_cache.zip", "data_cache"), @("cropacre_runs.zip", "runs"), @("cropacre_configs_local.zip", ""))) {
        $zip = Join-Path $DataDir $pair[0]
        if (-not (Test-Path $zip)) { Write-Warn2 "$($pair[0]) not found in $DataDir; skipped"; continue }
        $target = if ($pair[1]) { Join-Path $Repo $pair[1] } else { "" }
        if ($target -and (Test-Path $target) -and (Get-ChildItem $target -Force | Select-Object -First 1)) {
            Write-Ok "$($pair[1])\ already has files; not unpacking $($pair[0]) (delete the folder to unpack again)"
            continue
        }
        if (Test-Path $sums) {
            $line = Get-Content $sums | Where-Object { $_ -match [regex]::Escape($pair[0]) } | Select-Object -First 1
            if ($line) {
                $expected = $line.Split(" ")[0]
                $actual = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
                if ($actual -ne $expected) { Stop-Setup "$($pair[0]) is damaged (SHA-256 does not match SHA256SUMS.txt). Copy it again." }
                Write-Ok "$($pair[0]) checksum matches"
            }
        }
        Invoke-Checked $VenvPy @("-c", $unzip, $zip, $Repo) "Unpacking $($pair[0])"
        Write-Ok "unpacked $($pair[0])"
    }
}
foreach ($d in @("data_cache", "runs")) {
    if (Test-Path (Join-Path $Repo $d)) { Write-Ok "$d\ present" }
    else { Write-Warn2 "$d\ missing: the first run downloads the survey data and imagery again (slow). Use -DataDir to unpack the copies." }
}

# ------------------------------------------------------------------ 6. tests
if ($SkipTests) { Write-Step "Tests skipped (-SkipTests)" }
else {
    Write-Step "Running the tests"
    Invoke-Checked $VenvPy @("-m", "pytest", "tests", "-q") "The tests"
    Write-Ok "all tests passed"
}

# ------------------------------------------------------------------ 7. firewall (optional)
if ($OpenFirewall) {
    Write-Step "Windows Firewall rule for TCP $Port"
    $isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    $ruleName = "CropAcre dashboard (TCP $Port)"
    if (-not $isAdmin) {
        Write-Warn2 "Not an Administrator PowerShell: rule not added. Run this once as Administrator:"
        Write-Host "      New-NetFirewallRule -DisplayName '$ruleName' -Direction Inbound -Protocol TCP -LocalPort $Port -Action Allow -Profile Domain,Private"
    } elseif (Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue) {
        Write-Ok "rule '$ruleName' already exists"
    } else {
        New-NetFirewallRule -DisplayName $ruleName -Direction Inbound -Protocol TCP -LocalPort $Port -Action Allow -Profile Domain, Private | Out-Null
        Write-Ok "rule '$ruleName' added (Domain and Private networks only)"
    }
}

# ------------------------------------------------------------------ 8. dashboard
if ($NoDashboard) { Write-Step "Setup finished (-NoDashboard: dashboard not started)"; exit 0 }

Write-Step "Starting the dashboard on 0.0.0.0:$Port"
$busy = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($busy) { Stop-Setup "port $Port is already in use (process id $(@($busy)[0].OwningProcess)). Stop it or use -Port 8502." }
Write-Host "    On this workstation (also inside Remote Desktop):  http://localhost:$Port"
$ips = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } |
    Select-Object -ExpandProperty IPAddress
foreach ($ip in $ips) { Write-Host "    From another computer on the network:             http://${ip}:$Port" }
Write-Host "    The dashboard has no sign-in: use it only on the lab / university network." -ForegroundColor Yellow
Write-Host "    Press Ctrl+C in this window to stop it."
& $VenvPy -m streamlit run app\streamlit_app.py --server.address 0.0.0.0 --server.port $Port --server.headless true
exit $LASTEXITCODE
