# Start the OneCam app and open its page. The camera stays off until you press Start on the page; the app then starts the
# Inference server by itself. -NoBrowser: do not open the page.
param([switch]$NoBrowser)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\common.ps1"
$Logs = Join-Path $Repo "runtime\logs"
New-Item -ItemType Directory -Force $Logs | Out-Null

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
Write-Host "OneCam ready: $AppUrl  (camera off until you press Start)"
if (-not $NoBrowser) { Start-Process $AppUrl }
