# AgroDisease AI

Modular crop disease detection project. Phase 2A provides the local development environment and minimal API/frontend skeleton. No model, prediction behavior, or dataset is included yet.

## Requirements

- Windows 10/11, PowerShell
- Python 3.11 or newer supported by the selected PyTorch release
- Node.js and npm

Python 3.11 was not installed when this environment was prepared. Python 3.14.11 was available and is used for `.venv`; current official PyTorch instructions support Python 3.10–3.14 on Windows. If you specifically need Python 3.11, install it side by side from [python.org/downloads](https://www.python.org/downloads/), enable the Python Launcher option, then create `.venv` with `py -3.11 -m venv .venv`. This does not require changing the global Python installation.

## Backend setup

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

The `torch` and `torchvision` packages are installed from the official PyTorch pip index using its Windows/Pip/Python/CPU-compatible stable instructions (`pip install torch torchvision`). For CUDA, use the command selected on [PyTorch Start Locally](https://pytorch.org/get-started/locally/) for the machine's CUDA platform instead.

Start the API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload
```

Check `http://127.0.0.1:8000/api/health` or open `http://127.0.0.1:8000/docs`.

## Frontend setup

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Open the local URL printed by Vite (normally `http://localhost:5173`). Use `npm.cmd` in PowerShell if script execution blocks `npm.ps1`; do not change the execution policy.

## Project layout

- `backend/app/`: FastAPI application and future modules
- `backend/tests/`: backend tests
- `frontend/`: React + TypeScript + Vite client
- `model/`: reserved for model artifacts (none included)
- `datasets/plantvillage/`, `datasets/plantdoc/`: reserved dataset locations; downloads are intentionally omitted
- `data/recommendations.json`: empty knowledge-base scaffold
- `database/`: reserved for local database files

## Current scope

The API provides `GET /api/health` and `POST /api/predict`. The prediction route loads the existing EfficientNet-B0 checkpoint and applies input validation and a configurable confidence review threshold. Agrochemical recommendations and treatment guidance are not implemented.

## Prediction validation

`POST /api/predict` accepts JPG, PNG, and WEBP uploads up to 10 MB. Images must be at least 32 × 32 pixels and no larger than 40 million pixels. The initial review threshold is 60%, configurable with the `AGRODISEASE_CONFIDENCE_THRESHOLD_PERCENT` environment variable (range 0–100). Below threshold, the response status is `uncertain_prediction` and `predicted_disease` is `null`; the top three model outputs remain available for review. Returned confidence values are model scores, not calibrated probabilities.

## PlantVillage split preparation

The PlantVillage RGB repository snapshot is stored at `datasets/plantvillage/PlantVillage-Dataset/raw/color`. Its inspection report is in `datasets/plantvillage/`. Prepare the exact duplicate filtered, stratified split CSVs and class mapping with:

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
cd backend
..\.venv\Scripts\python.exe scripts\prepare_plantvillage.py --seed 42
```

The script writes `datasets/plantvillage/splits/` and split visualizations/reports to `results/plantvillage/`. It never deletes or modifies source images.

## EfficientNet-B0 training preparation

`backend/scripts/train_efficientnet.py` implements deadline-aware two-stage EfficientNet-B0 transfer learning. It reads train and validation only, requires CUDA by default, and writes run artifacts to a dedicated output directory. Defaults are batch size 32, classifier learning rate `0.001`, final-block learning rate `0.0001`, up to 30 epochs per stage, a 30-minute optimizer-time limit, and seed 42. It validates the data, saves best and latest checkpoints, and records completed epoch metrics.

`backend/scripts/benchmark_training.py` and `results/training/training_benchmark.md` are the earlier local CPU readiness benchmark; they are not evidence of remote GPU performance. See the remote GPU section below for CUDA benchmarking and training instructions.
## Remote GPU training pipeline

For the 30-minute CUDA training workflow, use [the Colab/Kaggle notebook](notebooks/AgroDisease_GPU_Training.ipynb) and [remote GPU instructions](notebooks/README_GPU_TRAINING.md). The notebook benchmarks the remote GPU first and leaves training disabled until explicitly enabled. It preserves the existing splits, uses train and validation data only, and writes run artifacts to a dedicated remote output directory. To create the dataset/script transfer bundle:

```powershell
.\.venv\Scripts\python.exe backend\scripts\package_remote_bundle.py --output remote_training\AgroDiseaseAI_remote_bundle.zip
```

Remote training and final test evaluation are separate steps. The test evaluator requires an explicit `--confirm-final` flag and must only be run after selecting a checkpoint.
