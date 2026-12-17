# AgroDisease AI remote GPU training

This workflow uses the existing PlantVillage splits without rebuilding them. It trains EfficientNet-B0 for at most 30 minutes of optimizer-time on a CUDA GPU, uses train and validation data only, and saves run artifacts to a dedicated output directory. The repository's local model directory is not used.

## Prepare and transfer the bundle

From the project root, create a transfer archive:

```powershell
.\.venv\Scripts\python.exe backend\scripts\package_remote_bundle.py --output remote_training\AgroDiseaseAI_remote_bundle.zip
```

The archive contains the RGB PlantVillage tree, existing train/validation/test split files, class mapping, training/benchmark/evaluation scripts, and this guide. The test CSV is included for later evaluation, but training code does not read it. Transfer and upload time are outside the GPU training budget. The packaging step copies files and leaves the original dataset and split files unchanged.

## Google Colab

1. Upload `notebooks/AgroDisease_GPU_Training.ipynb` and open it in Colab.
2. In **Runtime → Change runtime type**, select a GPU. The notebook checks CUDA and reports the GPU model and memory.
3. Put the zip in Google Drive, mount Drive when prompted, and set `AGRODISEASE_BUNDLE_ZIP` in the notebook setup cell to its path. Alternatively, extract the bundle under Drive and set `AGRODISEASE_DATA_ROOT` to the extracted `AgroDiseaseAI_remote_bundle` directory.
4. Run the setup and benchmark cells. Review the measured batch-size recommendation, then explicitly change `START_REMOTE_TRAINING` to `True` in the training cell to begin the remote run.
5. Run artifacts are written to Drive under `AgroDiseaseAI/remote_training/`. The notebook also records its wall-clock duration, which includes setup and validation overhead outside the 30-minute optimizer-time limit.

## Kaggle

Upload the bundle as a private Kaggle Dataset, attach it to a GPU Notebook, and enable GPU in Notebook settings. Extract or point the notebook's `AGRODISEASE_DATA_ROOT` setting at the attached dataset directory. Kaggle input is read-only; run outputs are written to `/kaggle/working/remote_training/`. Use **Save Version** to persist/download notebook outputs. Keep the runtime connected during benchmark and training.

The notebook detects Colab and Kaggle, but the paths can also be set manually with environment variables. It does not assume this project's local Windows paths. Only packages absent from the remote runtime are installed. The benchmark measures short training batches and a separate validation forward-pass sample; it never opens the test split. Batch 64 is tried only when explicitly enabled and free VRAM meets the configured threshold; otherwise batch 32 remains the baseline. The report includes peak process RAM, peak GPU memory, and throughput-based full-epoch estimates.

## Training and artifact behavior

The trainer uses 224×224 RGB images and ImageNet EfficientNet-B0 normalization. Stage 1 freezes the feature extractor and trains the classifier head with AdamW at learning rate `0.001`. If remaining time permits, Stage 2 unfreezes the final feature blocks and trains them with a lower `0.0001` learning rate while keeping the classifier trainable. This is partial fine-tuning, not full-network fine-tuning. AMP is enabled on CUDA. The first optimizer step starts the 30-minute deadline; dataset checks, weight/model setup, and data preparation are reported separately. Training, complete validation passes, and checkpoint saving are deadline-aware. Latest progress checkpoints and best completed-validation checkpoints are written atomically.

The output includes `best_model.pth`, `latest_checkpoint.pth`, class names, run configuration, JSON/CSV epoch history with accuracy and macro/weighted/per-class precision, recall, and F1, plots, a run report, and resource/timing data. No partial validation pass is used to select a checkpoint. A final test evaluator is provided separately and must be run only after choosing the model; it requires an explicit `--confirm-final` flag. Do not run that evaluator as part of training or model selection.

Example command for a remote shell after extracting the bundle:

```bash
python backend/scripts/benchmark_gpu.py --batch-size 32 --allow-batch-64 --output-dir remote_training/benchmark
python backend/scripts/train_efficientnet.py --split-dir datasets/plantvillage/splits --dataset-root datasets/plantvillage/PlantVillage-Dataset --output-dir remote_training/run_manual --batch-size 32 --deadline-minutes 30 --num-workers 4
```

The notebook is the recommended entry point because it selects platform paths, persists outputs, benchmarks first, and leaves training disabled until explicitly enabled. No remote training result is claimed until the notebook completes and its saved report is reviewed.
