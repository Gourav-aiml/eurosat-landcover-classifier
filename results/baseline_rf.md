# Random Forest Baseline Results (Validation Set Only)

- **Model:** `RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)`
- **Features:** Resized `32x32` RGB images flattened (`3,072` pixel features per image)
- **Seed:** `42`
- **Train Accuracy:** `1.0000` (100.00%)
- **Validation Accuracy:** `0.6785` (67.85%)

## Per-Class Validation Precision & Recall

| Class ID | Class Name | Precision | Recall | Support |
|---:|---|---:|---:|---:|
| 0 | AnnualCrop | 0.6043 | 0.6822 | 450 |
| 1 | Forest | 0.8627 | 0.8933 | 450 |
| 2 | HerbaceousVegetation | 0.6156 | 0.5800 | 450 |
| 3 | Highway | 0.5561 | 0.3173 | 375 |
| 4 | Industrial | 0.7165 | 0.8693 | 375 |
| 5 | Pasture | 0.6773 | 0.7767 | 300 |
| 6 | PermanentCrop | 0.5272 | 0.4133 | 375 |
| 7 | Residential | 0.5361 | 0.6600 | 450 |
| 8 | River | 0.6703 | 0.6507 | 375 |
| 9 | SeaLake | 0.9461 | 0.8978 | 450 |
| - | **Macro Average** | **0.6712** | **0.6741** | **4050** |
