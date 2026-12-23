@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
for %%F in (cnn112_train cnn112_eval cnn112_portrait) do (
    ".venv\Scripts\python.exe" -u %%F.py || exit /b 1
)
".venv\Scripts\python.exe" -m unittest test_cnn112 test_cnn2 test_cnn test_course test_project test_portrait.DatasetChecks
