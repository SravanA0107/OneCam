# Stop OneCam completely: camera, Inference server and app.
. "$PSScriptRoot\common.ps1"
$app = @(Get-AppProcess)
if (-not $app) { Write-Host "OneCam app not running" }
else {
    try { Invoke-RestMethod "$AppUrl/api/exit" -Method Post -TimeoutSec 5 | Out-Null } catch { }
    foreach ($p in $app) {
        Wait-Process -Id $p.ProcessId -Timeout 25 -ErrorAction SilentlyContinue
        if (Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue) { Stop-Process -Id $p.ProcessId -Force }
        Write-Host "Stopped OneCam app (pid $($p.ProcessId))"
    }
}
# A server left over from a killed app. It is only looked for if it answers, so WSL2 is not started just to stop it.
$url = Get-InferenceUrl
if ($url -match '//(127\.0\.0\.1|localhost)[:/]' -and (Test-Url "$url/info")) {
    wsl.exe -e pkill -f "uvicorn serve_app:app"
    Start-Sleep 3
}
if (Test-Url "$url/info") { Write-Host "Inference server still responding at $url" } else { Write-Host "Inference server stopped" }
