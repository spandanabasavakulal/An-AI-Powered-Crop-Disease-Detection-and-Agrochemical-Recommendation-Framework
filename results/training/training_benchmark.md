# EfficientNet-B0 training readiness benchmark

- Run time (UTC): 2026-12-15T06:10:27.514611+00:00
- CPU: AMD Ryzen 7 7730U with Radeon Graphics (16 logical processors)
- PyTorch: 2.15.0+cpu
- RAM: 15.34 GiB total; 6.10 GiB available before benchmark; peak process working set 3227 MiB
- NVIDIA/CUDA: unavailable; `nvidia-smi` not found
- Available GPU memory: N/A; no CUDA-visible device.
- Dataset split paths: `datasets/plantvillage/splits/train.csv`, `datasets/plantvillage/splits/validation.csv`
- Test CSV accessed: **No** (training and selection load only train/validation CSVs)
- Class map: 38 labels from `datasets/plantvillage/splits/class_names.json`; train/validation row and label checks passed.

## Pretrained weights and model

- Torchvision weights enum: `IMAGENET1K_V1`
- Official URL: https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth
- Local checkpoint: `C:\Users\HP\Desktop\AgroDisease AI\.cache\torch\hub\checkpoints\efficientnet_b0_rwightman-7f5810bc.pth` (21,444,401 bytes)
- Official SHA-prefix validation and model load: passed
- Architecture: EfficientNet-B0; pretrained classifier had 1000 outputs; replacement classifier has 38 outputs.
- Parameters: 4,056,226

## Input pipeline

- RGB input size: 224 × 224; ImageNet mean `[0.485, 0.456, 0.406]`; std `[0.229, 0.224, 0.225]`.
- Training-only transforms: RandomResizedCrop (scale 0.8–1.0), horizontal flip, and ±15° rotation.
- Validation transforms: deterministic resize to 224 × 224; no augmentation; evaluation mode and inference/no-grad context.

## Checkpoint and reproducibility review

- Best checkpoint is saved to `model/efficientnet_b0.pth` when validation loss improves; validation accuracy breaks exact loss ties.
- Per-epoch train/validation loss and accuracy are logged to `model/training_history.json`; run configuration is logged to `model/training_config.json`.
- Default seed 42 seeds Python, NumPy, PyTorch, and the shuffled training DataLoader; deterministic algorithms are enabled with `warn_only=True`.
- Early stopping monitors validation loss. The test CSV is not loaded for optimization, early stopping, or checkpoint selection.

## Batch-32 benchmark

- Training: 160 images over 5 measured optimizer steps, plus one warm-up step.
- Training mean batch time: 5.938 s; images/second: 5.39.
- Validation: 160 images over 5 measured batches, plus one warm-up batch.
- Validation mean batch time: 1.739 s; images/second: 18.40.
- Peak GPU memory: N/A (CPU-only build).
- Benchmark-only optimizer updates were discarded; no model checkpoint or training metrics were saved.

## Full-run estimate

- Training set: 43,427 images; validation set: 5,428 images.
- At batch size 32: approximately 1,358 training batches and 170 validation batches per epoch.
- Estimated training pass: 2.24 hours/epoch.
- Estimated validation pass: 0.08 hours/epoch.
- Estimated combined epoch: 2.32 hours; 10 epochs: 23.22 hours.
- Estimates linearly extrapolate the measured batch throughput and exclude startup, checkpoint I/O, thermal throttling, and early stopping. Treat them as planning estimates, not guarantees.

## Recommendation

Use batch size 32 for the approved run if the measured peak working set and remaining system RAM remain within the reported limits. Start with learning rate 1e-4, AdamW, seed 42, and a 3-epoch pilot (`--epochs 3`); if throughput and validation behavior are acceptable, a later run can allow up to 10 epochs with patience 3. Keep num_workers=0 on this Windows CPU setup.

Full training was not started.
