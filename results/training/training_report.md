# AgroDisease AI remote training report

- Status: **completed_or_stopped_with_validation_checkpoint**
- Started (UTC): 2026-12-16T06:21:04.043959+00:00
- Architecture: EfficientNet-B0; classes: 38
- GPU: Tesla T4 (CUDA: True)
- Batch size: 64; image size: 224 × 224; AMP: True
- Deadline: 30.0 minutes; measured budget elapsed: 1689.6 seconds
- Dataset preparation: 10.8 seconds
- Model initialization and pretrained-weight loading: 0.2 seconds
- Training compute time: 1491.2 seconds
- Validation time: 154.4 seconds
- Checkpoint saving time: 28.8 seconds
- Total end-to-end script time: 1700.8 seconds
- Completed epochs: 10; optimizer batches: 6790
- Samples processed in current epoch: 43427/43427 (100.00%)
- Total sample exposures: 434270
- Best validation checkpoint: /content/remote_training/run_20261216_062100/best_model.pth
- Latest checkpoint: /content/remote_training/run_20261216_062100/latest_checkpoint.pth
- Peak GPU memory allocated: 392.0 MiB
- Test CSV accessed by this run: **No**
- Stop reason: remaining budget is insufficient for another estimated full epoch and validation

## Completed epoch records

| Epoch | Stage | Train loss | Train acc | Val loss | Val acc | Macro F1 | Weighted F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | feature_extraction | 0.6837 | 0.8556 | 0.2271 | 0.9469 | 0.9312 | 0.9462 |
| 2 | feature_extraction | 0.2614 | 0.9307 | 0.1584 | 0.9582 | 0.9468 | 0.9579 |
| 3 | feature_extraction | 0.2066 | 0.9415 | 0.1350 | 0.9619 | 0.9509 | 0.9618 |
| 4 | feature_extraction | 0.1824 | 0.9452 | 0.1215 | 0.9667 | 0.9585 | 0.9670 |
| 5 | feature_extraction | 0.1677 | 0.9498 | 0.1189 | 0.9641 | 0.9559 | 0.9643 |
| 6 | feature_extraction | 0.1568 | 0.9512 | 0.1036 | 0.9690 | 0.9602 | 0.9689 |
| 7 | feature_extraction | 0.1516 | 0.9525 | 0.1037 | 0.9679 | 0.9605 | 0.9680 |
| 8 | feature_extraction | 0.1453 | 0.9547 | 0.1017 | 0.9705 | 0.9621 | 0.9704 |
| 9 | feature_extraction | 0.1432 | 0.9543 | 0.0957 | 0.9705 | 0.9634 | 0.9706 |
| 10 | feature_extraction | 0.1389 | 0.9549 | 0.0921 | 0.9722 | 0.9665 | 0.9722 |

## Data integrity

- Train rows checked: 43427
- Validation rows checked: 5428
- Missing images: 0
- Corrupted images: 0
- Unreadable images: 0
- Invalid images are reported and cause preflight to stop; no rows are silently skipped.

Full training and final test evaluation are separate; no test metrics are present in this report.
