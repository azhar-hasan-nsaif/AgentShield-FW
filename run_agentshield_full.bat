@echo off
setlocal EnableExtensions EnableDelayedExpansion

title AgentShield-FW Full System Launcher

set "ROOT=%~dp0"
set "ROOT=%ROOT:~0,-1%"
set "API_HOST=127.0.0.1"
set "API_PORT=8000"
set "DASHBOARD_PORT=8501"
set "LOG_DIR=%ROOT%\proof_of_work\runtime_logs"
set "DATASET_MANIFEST=%ROOT%\datasets\public_normalized\manifest.json"
set "BASELINE_MANIFEST=%ROOT%\proof_of_work\baselines\manifest.json"
set "OPEN_URL=http://%API_HOST%:%DASHBOARD_PORT%"
set "REFRESH_DATA=0"
set "REFRESH_BASELINES=0"
set "SKIP_CHECKS=0"
set "SHOW_HELP=0"
set "NO_OPEN=0"
set "NO_PAUSE=0"

for %%A in (%*) do (
    if /I "%%~A"=="--help" set "SHOW_HELP=1"
    if /I "%%~A"=="-h" set "SHOW_HELP=1"
    if /I "%%~A"=="--refresh-data" set "REFRESH_DATA=1"
    if /I "%%~A"=="--refresh-baselines" set "REFRESH_BASELINES=1"
    if /I "%%~A"=="--skip-checks" set "SKIP_CHECKS=1"
    if /I "%%~A"=="--no-open" set "NO_OPEN=1"
    if /I "%%~A"=="--no-pause" set "NO_PAUSE=1"
)

cd /d "%ROOT%" || (
    echo [ERROR] Cannot enter project folder: "%ROOT%"
    exit /b 1
)

if "%SHOW_HELP%"=="1" (
    echo AgentShield-FW launcher
    echo.
    echo Usage:
    echo   run_agentshield_full.bat [--refresh-data] [--refresh-baselines] [--skip-checks]
    echo.
    echo Options:
    echo   --refresh-data       Rebuild datasets/public_normalized from datasets/3data.
    echo   --refresh-baselines  Re-run baselines against datasets/public_normalized.
    echo   --skip-checks        Skip torch/transformers/CUDA/model validation.
    echo   --no-open            Do not open the browser after startup.
    echo   --no-pause           Exit immediately after startup succeeds.
    echo   --help               Show this help text.
    exit /b 0
)

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%" >nul 2>&1

echo.
echo ============================================================
echo  AgentShield-FW Full System
echo ============================================================
echo  Root:      %ROOT%
echo  API:       http://%API_HOST%:%API_PORT%
echo  Dashboard: %OPEN_URL%
echo  Logs:      %LOG_DIR%
echo.

where uv >nul 2>&1
if errorlevel 1 (
    echo [ERROR] uv is not available in PATH.
    echo Install uv first, then rerun this file.
    pause
    exit /b 1
)

if "%SKIP_CHECKS%"=="0" (
    echo [1/6] Checking local Python runtime packages...
    uv run python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('transformers', transformers.__version__)" > "%LOG_DIR%\runtime_package_check.log" 2>&1
    if errorlevel 1 (
        echo [WARN] torch/transformers check failed. Trying offline install from libs...
        if not exist "%ROOT%\libs" (
            echo [ERROR] libs folder was not found: "%ROOT%\libs"
            type "%LOG_DIR%\runtime_package_check.log"
            pause
            exit /b 1
        )
        uv pip install --no-index --find-links "%ROOT%\libs" torch transformers > "%LOG_DIR%\offline_install.log" 2>&1
        if errorlevel 1 (
            echo [ERROR] Offline install failed. See:
            echo   %LOG_DIR%\offline_install.log
            pause
            exit /b 1
        )
    )

    echo [2/6] Validating CUDA and local model folders...
    uv run agentshield-fw validate-local-models > "%LOG_DIR%\validate_local_models.log" 2>&1
    if errorlevel 1 (
        echo [ERROR] Local model/CUDA validation failed. See:
        echo   %LOG_DIR%\validate_local_models.log
        type "%LOG_DIR%\validate_local_models.log"
        pause
        exit /b 1
    )
) else (
    echo [1/6] Runtime checks skipped by --skip-checks.
)

if "%REFRESH_DATA%"=="1" (
    echo [3/6] Refreshing normalized local datasets...
    uv run agentshield-fw integrate-3data --local-root datasets/3data --output-dir datasets/public_normalized --docs-dir docs/datasets > "%LOG_DIR%\integrate_3data.log" 2>&1
    if errorlevel 1 (
        echo [ERROR] Dataset integration failed. See:
        echo   %LOG_DIR%\integrate_3data.log
        pause
        exit /b 1
    )
) else (
    if exist "%DATASET_MANIFEST%" (
        echo [3/6] Normalized dataset exists. Use --refresh-data to rebuild.
    ) else (
        echo [3/6] Normalized dataset missing. Building from datasets\3data...
        uv run agentshield-fw integrate-3data --local-root datasets/3data --output-dir datasets/public_normalized --docs-dir docs/datasets > "%LOG_DIR%\integrate_3data.log" 2>&1
        if errorlevel 1 (
            echo [ERROR] Dataset integration failed. See:
            echo   %LOG_DIR%\integrate_3data.log
            pause
            exit /b 1
        )
    )
)

if "%REFRESH_BASELINES%"=="1" (
    echo [4/6] Refreshing baseline artifacts on normalized dataset...
    uv run agentshield-fw run-baselines --dataset-dir datasets/public_normalized --output-dir proof_of_work/baselines --model-config-path configs/models.yaml > "%LOG_DIR%\run_baselines.log" 2>&1
    if errorlevel 1 (
        echo [ERROR] Baseline run failed. See:
        echo   %LOG_DIR%\run_baselines.log
        pause
        exit /b 1
    )
) else (
    if exist "%BASELINE_MANIFEST%" (
        echo [4/6] Baseline artifacts exist. Use --refresh-baselines to rebuild.
    ) else (
        echo [4/6] Baseline artifacts missing. Building them now...
        uv run agentshield-fw run-baselines --dataset-dir datasets/public_normalized --output-dir proof_of_work/baselines --model-config-path configs/models.yaml > "%LOG_DIR%\run_baselines.log" 2>&1
        if errorlevel 1 (
            echo [ERROR] Baseline run failed. See:
            echo   %LOG_DIR%\run_baselines.log
            pause
            exit /b 1
        )
    )
)

echo [5/6] Starting API and dashboard...
call :ensure_port_free %API_PORT% "API"
if errorlevel 1 exit /b 1
call :ensure_port_free %DASHBOARD_PORT% "Dashboard"
if errorlevel 1 exit /b 1

start "AgentShield-FW API :%API_PORT%" cmd /k "cd /d ""%ROOT%"" && uv run uvicorn agentshield_fw.api.app:create_app --factory --host %API_HOST% --port %API_PORT% > ""%LOG_DIR%\api.log"" 2>&1"
start "AgentShield-FW Dashboard :%DASHBOARD_PORT%" cmd /k "cd /d ""%ROOT%"" && set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false && set STREAMLIT_SERVER_HEADLESS=true && uv run streamlit run src/agentshield_fw/dashboard/app.py --server.address %API_HOST% --server.port %DASHBOARD_PORT% --server.headless true --browser.gatherUsageStats false > ""%LOG_DIR%\dashboard.log"" 2>&1"

echo [6/6] Waiting for services...
call :wait_for_http "http://%API_HOST%:%API_PORT%/healthz" 60 "API"
if errorlevel 1 (
    echo [ERROR] API did not become ready. See:
    echo   %LOG_DIR%\api.log
    pause
    exit /b 1
)

call :wait_for_http "%OPEN_URL%" 60 "Dashboard"
if errorlevel 1 (
    echo [ERROR] Dashboard did not become ready. See:
    echo   %LOG_DIR%\dashboard.log
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  AgentShield-FW is running.
echo ============================================================
echo  API health: %API_HOST%:%API_PORT%/healthz
echo  Dashboard:  %OPEN_URL%
echo.
echo  Close the two AgentShield-FW command windows to stop services.
echo  Logs:
echo    %LOG_DIR%\api.log
echo    %LOG_DIR%\dashboard.log
echo.
if "%NO_OPEN%"=="0" start "" "%OPEN_URL%"
if "%NO_PAUSE%"=="0" pause
exit /b 0

:ensure_port_free
set "PORT=%~1"
set "NAME=%~2"
powershell -NoProfile -ExecutionPolicy Bypass -Command "if (Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue) { exit 1 } else { exit 0 }" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Port %PORT% for %NAME% is already in use.
    echo Stop the existing service or change the port inside this .bat file.
    exit /b 1
)
exit /b 0

:wait_for_http
set "URL=%~1"
set "MAX_SECONDS=%~2"
set "NAME=%~3"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$deadline=(Get-Date).AddSeconds(%MAX_SECONDS%); do { try { $r=Invoke-WebRequest -UseBasicParsing -Uri '%URL%' -TimeoutSec 2; if ($r.StatusCode -ge 200 -and $r.StatusCode -lt 500) { exit 0 } } catch {}; Start-Sleep -Seconds 1 } while ((Get-Date) -lt $deadline); exit 1" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] %NAME% readiness check timed out at %URL%
    exit /b 1
)
exit /b 0
