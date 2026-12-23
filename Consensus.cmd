@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
set "PYTHONUTF8=1"
if not exist "data\course_cnn\v2\long.pt" (
  echo Run Train112.cmd after training the 16-epoch v2 model.
  exit /b 1
)
if not exist "data\transfer" mkdir "data\transfer"
if not exist "data\transfer\whole.json" (
  curl.exe -fsSL --retry 3 https://huggingface.co/datasets/msdkhairi/coco2017/resolve/main/coco_wholebody_val_v1.0.json -o data\transfer\whole.partial || exit /b 1
  ren data\transfer\whole.partial whole.json || exit /b 1
)
if not exist "data\transfer\val.zip" (
  curl.exe -fsSL --retry 3 https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip -o data\transfer\val.partial || exit /b 1
  ren data\transfer\val.partial val.zip || exit /b 1
)
for %%F in (consensus consensus_audit consensus_eval consensus_speed) do (
  "%PY%" -u %%F.py || exit /b 1
)
"%PY%" -m unittest test_consensus test_cnn112 test_cnn2 test_cnn test_course test_project test_portrait.DatasetChecks
