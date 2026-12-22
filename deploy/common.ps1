# Shared by start.ps1 and stop.ps1.
$Repo = Split-Path -Parent $PSScriptRoot
$AppPort = 8600
$AppUrl = "http://127.0.0.1:$AppPort"

function Get-InferenceUrl {
    if ($env:INFERENCE_URL) { return $env:INFERENCE_URL.TrimEnd('/') }
    $envFile = Join-Path $Repo ".env"
    if (Test-Path $envFile) {
        foreach ($line in Get-Content $envFile) {
            if ($line -match '^\s*INFERENCE_URL\s*=\s*(\S+)') { return $Matches[1].TrimEnd('/') }
        }
    }
    return "http://127.0.0.1:9001"
}

function Test-Url($Url) {
    try { Invoke-RestMethod $Url -TimeoutSec 3 | Out-Null; return $true } catch { return $false }
}

# The process listening on the app port, only if it really is this app ("python -m app").
function Get-AppProcess {
    Get-NetTCPConnection -LocalPort $AppPort -State Listen -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique |
        ForEach-Object { Get-CimInstance Win32_Process -Filter "ProcessId=$_" } |
        Where-Object { $_.CommandLine -match '-m\s+app\s*$' }
}
