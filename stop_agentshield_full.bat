@echo off
setlocal EnableExtensions

title Stop AgentShield-FW Local Services

set "API_PORT=8000"
set "DASHBOARD_PORT=8501"

echo Stopping AgentShield-FW services on ports %API_PORT% and %DASHBOARD_PORT%...

powershell -NoProfile -ExecutionPolicy Bypass -Command "$ports=@(%API_PORT%,%DASHBOARD_PORT%); $servicePids=@(); foreach ($port in $ports) { $servicePids += Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess }; $servicePids = $servicePids | Sort-Object -Unique; foreach ($procId in $servicePids) { if ($procId -and $procId -ne $PID) { Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue; Write-Host ('Stopped PID ' + $procId) } }"

echo Done.
pause
