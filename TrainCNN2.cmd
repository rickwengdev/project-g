@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
set "PYTHONUTF8=1"
if not exist "%PY%" (
    python -m venv .venv || exit /b 1
)
"%PY%" -m pip install -r requirements.lock || exit /b 1
"%PY%" -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128 || exit /b 1
"%PY%" -c "from experiments.single import dataset as d; d.LOCAL.mkdir(exist_ok=True,parents=True); d.fetch_archive(d.TRAIN,d.PLAN['train_url'],d.PLAN['train_sha256']); [d.fetch_archive(d.DATA/n,*d.FILES['data/'+n]) for n in ['val.zip','split.zip']]; from experiments.l4 import novel; novel.fetch()" || exit /b 1
"%PY%" -m experiments.frontier.assets wider_face_val.mat wider_easy_val.mat wider_medium_val.mat wider_hard_val.mat || exit /b 1
if not exist "data\course_cnn\labels.json" (
    "%PY%" -u cnn_data.py || exit /b 1
)
for %%F in (cnn2_data cnn2_train cnn2_eval cnn2_report) do (
    "%PY%" -u %%F.py || exit /b 1
)
"%PY%" -m unittest test_cnn test_cnn2

