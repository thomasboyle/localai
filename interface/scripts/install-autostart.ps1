# Registers a per-user logon Scheduled Task to start the UI server.
# Reversible via uninstall-autostart.ps1
$ErrorActionPreference = 'Stop'
$iface = Split-Path $PSScriptRoot -Parent
$node = (Get-Command node -ErrorAction Stop).Source
$taskName = 'LocalAI-Interface-UI'
$arg = "`"$iface\server\index.js`""
$action = New-ScheduledTaskAction -Execute $node -Argument $arg -WorkingDirectory $iface
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -ExecutionTimeLimit ([TimeSpan]::Zero)
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Force | Out-Null
Write-Host "Registered Scheduled Task: $taskName"
Write-Host "  Execute: $node"
Write-Host "  Argument: $arg"
Write-Host "  WorkingDirectory: $iface"
Write-Host "  Trigger: At logon for $env:USERNAME"
Write-Host "Remove with: powershell -File `"$PSScriptRoot\uninstall-autostart.ps1`""
