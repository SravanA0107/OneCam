# Start OneCam: the self-hosted Roboflow Inference server (WSL2) if needed, then the operator app.
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\common.ps1"
$InferenceUrl = Get-InferenceUrl
$Logs = Join-Path $Repo "runtime\logs"
New-Item -ItemType Directory -Force $Logs | Out-Null

# 1. Inference server
if (Test-Url "$InferenceUrl/info") { Write-Host "Inference server already running at $InferenceUrl" }
else {
    Write-Host "Starting Roboflow Inference server (WSL2)..."
    $winPath = Join-Path $PSScriptRoot "edge\start_edge_server.sh"
    $edgeScript = (wsl.exe -e wslpath -a ($winPath -replace '\\', '/')).Trim()
    # wsl.exe stays alive (hidden) as the client that keeps the WSL2 instance and the server running.
    Start-Process wsl.exe -WindowStyle Hidden -ArgumentList "-e bash `"$edgeScript`""
    $ok = $false
    foreach ($i in 1..90) { Start-Sleep 2; if (Test-Url "$InferenceUrl/info") { $ok = $true; break } }
    if (-not $ok) { throw "Inference server did not become healthy at $InferenceUrl (see docs/SETUP.md, Troubleshooting)" }
}
$info = Invoke-RestMethod "$InferenceUrl/info" -TimeoutSec 5
Write-Host "Inference healthy: $($info.name) $($info.version)"

# 2. Operator app
if (Get-AppProcess) { Write-Host "OneCam app already running" }
else {
    if (Get-NetTCPConnection -LocalPort $AppPort -State Listen -ErrorAction SilentlyContinue) {
        throw "Port $AppPort is used by another program"
    }
    Write-Host "Starting OneCam app..."
    $py = Join-Path $Repo ".venv\Scripts\python.exe"
    if (-not (Test-Path $py)) { throw "Python venv not found at $py" }
    Start-Process $py -WorkingDirectory $Repo -WindowStyle Hidden -ArgumentList '-m', 'app' `
        -RedirectStandardOutput (Join-Path $Logs "app.out.log") -RedirectStandardError (Join-Path $Logs "app.err.log")
    $ok = $false
    foreach ($i in 1..40) { Start-Sleep 1; if (Test-Url "$AppUrl/health") { $ok = $true; break } }
    if (-not $ok) { throw "OneCam app did not become healthy at $AppUrl (see runtime\logs\app.err.log)" }
}
Write-Host "OneCam ready: $AppUrl"
