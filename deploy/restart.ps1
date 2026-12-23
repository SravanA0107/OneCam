# Restart the OneCam app. The camera stays off until you press Start on the page.
param([switch]$NoBrowser)
& "$PSScriptRoot\stop.ps1"
& "$PSScriptRoot\start.ps1" -NoBrowser:$NoBrowser
