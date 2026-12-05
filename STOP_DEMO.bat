@echo off
rem Stops every CrownZero demo process (dashboard, orchestrator, logger, auto battles, supervisor).
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_demo.py|league_orchestrator|-m ui.dashboard|decision_logger.py|auto_match_loop.py|demo_supervisor.ps1' -and $_.ProcessId -ne $PID } | ForEach-Object { try { Stop-Process -Id $_.ProcessId -Force -ErrorAction Stop } catch {} }"
if /i not "%~1"=="quiet" echo CrownZero demo stopped.
