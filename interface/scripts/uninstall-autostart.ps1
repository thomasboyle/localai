$ErrorActionPreference = 'Stop'
$taskName = 'LocalAI-Interface-UI'
Unregister-ScheduledTask -TaskName $taskName -Confirm:$false -ErrorAction SilentlyContinue
Write-Host "Removed Scheduled Task (if present): $taskName"
