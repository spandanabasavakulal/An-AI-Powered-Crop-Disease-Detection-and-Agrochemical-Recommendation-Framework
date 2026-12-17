# PlantVillage deduplicated split report

- Source commit: `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`
- Random seed: 42
- Original images: 54305
- Exact duplicate groups removed: 21 groups / 21 redundant files
- Unique images in splits: 54284
- Classes: 38

## Split counts

| Split | Images | Actual proportion |
|---|---:|---:|
| Train | 43427 | 80.00% |
| Validation | 5428 | 10.00% |
| Test | 5429 | 10.00% |

## Per-class split counts

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| `Apple___Apple_scab` | 504 | 63 | 63 |
| `Apple___Black_rot` | 497 | 62 | 62 |
| `Apple___Cedar_apple_rust` | 220 | 28 | 27 |
| `Apple___healthy` | 1310 | 164 | 164 |
| `Blueberry___healthy` | 1202 | 150 | 150 |
| `Cherry_(including_sour)___healthy` | 683 | 86 | 85 |
| `Cherry_(including_sour)___Powdery_mildew` | 842 | 105 | 105 |
| `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | 410 | 52 | 51 |
| `Corn_(maize)___Common_rust_` | 954 | 119 | 119 |
| `Corn_(maize)___healthy` | 930 | 116 | 116 |
| `Corn_(maize)___Northern_Leaf_Blight` | 788 | 99 | 98 |
| `Grape___Black_rot` | 944 | 118 | 118 |
| `Grape___Esca_(Black_Measles)` | 1106 | 138 | 139 |
| `Grape___healthy` | 338 | 43 | 42 |
| `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)` | 861 | 107 | 108 |
| `Orange___Haunglongbing_(Citrus_greening)` | 4405 | 551 | 551 |
| `Peach___Bacterial_spot` | 1837 | 230 | 230 |
| `Peach___healthy` | 288 | 36 | 36 |
| `Pepper,_bell___Bacterial_spot` | 798 | 99 | 100 |
| `Pepper,_bell___healthy` | 1182 | 148 | 148 |
| `Potato___Early_blight` | 800 | 100 | 100 |
| `Potato___healthy` | 122 | 15 | 15 |
| `Potato___Late_blight` | 800 | 100 | 100 |
| `Raspberry___healthy` | 297 | 37 | 37 |
| `Soybean___healthy` | 4072 | 509 | 509 |
| `Squash___Powdery_mildew` | 1468 | 183 | 184 |
| `Strawberry___healthy` | 365 | 46 | 45 |
| `Strawberry___Leaf_scorch` | 887 | 111 | 111 |
| `Tomato___Bacterial_spot` | 1702 | 212 | 213 |
| `Tomato___Early_blight` | 800 | 100 | 100 |
| `Tomato___healthy` | 1268 | 158 | 159 |
| `Tomato___Late_blight` | 1521 | 190 | 190 |
| `Tomato___Leaf_Mold` | 762 | 95 | 95 |
| `Tomato___Septoria_leaf_spot` | 1417 | 177 | 177 |
| `Tomato___Spider_mites Two-spotted_spider_mite` | 1341 | 167 | 168 |
| `Tomato___Target_Spot` | 1123 | 140 | 141 |
| `Tomato___Tomato_mosaic_virus` | 298 | 38 | 37 |
| `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | 4285 | 536 | 536 |

## Leakage checks

- train_vs_validation: 0 shared image paths; 0 shared group IDs.
- train_vs_test: 0 shared image paths; 0 shared group IDs.
- validation_vs_test: 0 shared image paths; 0 shared group IDs.
- All 38 classes are represented in each split.

## Duplicate handling

One lexicographically first path per exact SHA-256 group is retained. Original image files remain untouched. The hash and removed paths for all groups are listed in `split_summary.json`.
