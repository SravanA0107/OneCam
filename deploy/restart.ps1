# Restart OneCam (also frees GPU memory held by previously loaded models on the inference server).
& "$PSScriptRoot\stop.ps1"
Start-Sleep 3
& "$PSScriptRoot\start.ps1"
