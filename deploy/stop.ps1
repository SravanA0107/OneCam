# Stop OneCam: the operator app, then the WSL2 Roboflow Inference server ($env:ONECAM_KEEP_EDGE="1" keeps the server).
. "$PSScriptRoot\common.ps1"
$app = @(Get-AppProcess)
if (-not $app) { Write-Host "OneCam app not running" }
foreach ($p in $app) { Stop-Process -Id $p.ProcessId -Force; Write-Host "Stopped OneCam app (pid $($p.ProcessId))" }
if ($env:ONECAM_KEEP_EDGE -ne "1") {
    wsl.exe -e pkill -f "uvicorn serve_app:app"
    Start-Sleep 2
    if (Test-Url "$(Get-InferenceUrl)/info") { Write-Host "Inference server still responding" }
    else { Write-Host "Inference server stopped" }
}
