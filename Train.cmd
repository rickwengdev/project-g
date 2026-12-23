@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
set "PYTHONUTF8=1"
if not exist "%PY%" python -m venv .venv || exit /b 1
"%PY%" -m pip install -r requirements.lock || exit /b 1
"%PY%" -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128 || exit /b 1
for %%F in (fetch make_age quantize) do (
    "%PY%" -u %%F.py || exit /b 1
)
"%PY%" -u course_train.py --refresh || exit /b 1
"%PY%" -u deep_age.py || exit /b 1
"%PY%" -u baselines.py || exit /b 1
"%PY%" -u course_report.py || exit /b 1
"%PY%" -m unittest test_project test_course test_portrait.DatasetChecks
