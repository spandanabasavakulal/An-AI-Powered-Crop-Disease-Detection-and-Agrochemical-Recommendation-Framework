# Final PlantVillage test evaluation

This evaluation was run after model selection on the validation set. The test split was not used during training or checkpoint selection.

- Checkpoint: `/content/remote_training/run_20261216_062100/best_model.pth`
- Test examples: 5429
- Accuracy: 0.9718
- Macro precision / recall / F1: 0.9671 / 0.9640 / 0.9650
- Weighted precision / recall / F1: 0.9725 / 0.9718 / 0.9719

## Per-class classification report

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `Apple___Apple_scab` | 0.9839 | 0.9683 | 0.9760 | 63 |
| `Apple___Black_rot` | 0.9833 | 0.9516 | 0.9672 | 62 |
| `Apple___Cedar_apple_rust` | 1.0000 | 1.0000 | 1.0000 | 27 |
| `Apple___healthy` | 0.9812 | 0.9573 | 0.9691 | 164 |
| `Blueberry___healthy` | 0.9801 | 0.9867 | 0.9834 | 150 |
| `Cherry_(including_sour)___healthy` | 0.9659 | 1.0000 | 0.9827 | 85 |
| `Cherry_(including_sour)___Powdery_mildew` | 1.0000 | 0.9810 | 0.9904 | 105 |
| `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | 0.9348 | 0.8431 | 0.8866 | 51 |
| `Corn_(maize)___Common_rust_` | 1.0000 | 0.9832 | 0.9915 | 119 |
| `Corn_(maize)___healthy` | 0.9915 | 1.0000 | 0.9957 | 116 |
| `Corn_(maize)___Northern_Leaf_Blight` | 0.8952 | 0.9592 | 0.9261 | 98 |
| `Grape___Black_rot` | 0.9732 | 0.9237 | 0.9478 | 118 |
| `Grape___Esca_(Black_Measles)` | 0.9514 | 0.9856 | 0.9682 | 139 |
| `Grape___healthy` | 0.9767 | 1.0000 | 0.9882 | 42 |
| `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)` | 1.0000 | 0.9722 | 0.9859 | 108 |
| `Orange___Haunglongbing_(Citrus_greening)` | 0.9982 | 0.9982 | 0.9982 | 551 |
| `Peach___Bacterial_spot` | 0.9868 | 0.9783 | 0.9825 | 230 |
| `Peach___healthy` | 0.8780 | 1.0000 | 0.9351 | 36 |
| `Pepper,_bell___Bacterial_spot` | 0.9898 | 0.9700 | 0.9798 | 100 |
| `Pepper,_bell___healthy` | 0.9800 | 0.9932 | 0.9866 | 148 |
| `Potato___Early_blight` | 0.9615 | 1.0000 | 0.9804 | 100 |
| `Potato___healthy` | 0.9333 | 0.9333 | 0.9333 | 15 |
| `Potato___Late_blight` | 0.9898 | 0.9700 | 0.9798 | 100 |
| `Raspberry___healthy` | 1.0000 | 1.0000 | 1.0000 | 37 |
| `Soybean___healthy` | 0.9941 | 0.9921 | 0.9931 | 509 |
| `Squash___Powdery_mildew` | 1.0000 | 1.0000 | 1.0000 | 184 |
| `Strawberry___healthy` | 1.0000 | 0.9556 | 0.9773 | 45 |
| `Strawberry___Leaf_scorch` | 1.0000 | 1.0000 | 1.0000 | 111 |
| `Tomato___Bacterial_spot` | 0.9709 | 0.9390 | 0.9547 | 213 |
| `Tomato___Early_blight` | 0.9140 | 0.8500 | 0.8808 | 100 |
| `Tomato___healthy` | 0.9753 | 0.9937 | 0.9844 | 159 |
| `Tomato___Late_blight` | 0.9175 | 0.9368 | 0.9271 | 190 |
| `Tomato___Leaf_Mold` | 0.9667 | 0.9158 | 0.9405 | 95 |
| `Tomato___Septoria_leaf_spot` | 0.8550 | 0.9661 | 0.9072 | 177 |
| `Tomato___Spider_mites Two-spotted_spider_mite` | 0.9408 | 0.9464 | 0.9436 | 168 |
| `Tomato___Target_Spot` | 0.9565 | 0.9362 | 0.9462 | 141 |
| `Tomato___Tomato_mosaic_virus` | 0.9412 | 0.8649 | 0.9014 | 37 |
| `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | 0.9813 | 0.9795 | 0.9804 | 536 |

## Confusion matrix

See `confusion_matrix.png`.
