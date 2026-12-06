# Final Test Set Evaluation Results (4,050 Held-Out Images)

- **Test set size:** `4050` images (from `results/split_indices.json`, evaluated once)
- **95% Confidence Interval method:** Normal approximation `acc ± 1.96 * sqrt(acc * (1 - acc) / n)` with `n = 4050`

## 1. Accuracy per Run

| Model | Version | Seed | Test Accuracy | 95% CI | Errors / 4050 |
|---|---|---:|---:|---:|---:|
| ResNet18 | No Augmentation | 42 | 94.59% | [93.90%, 95.29%] (±0.70%) | 219 |
| ResNet18 | No Augmentation | 43 | 94.32% | [93.61%, 95.03%] (±0.71%) | 230 |
| ResNet18 | No Augmentation | 44 | 94.05% | [93.32%, 94.78%] (±0.73%) | 241 |
| ResNet18 | With Augmentation | 42 | 96.54% | [95.98%, 97.11%] (±0.56%) | 140 |
| ResNet18 | With Augmentation | 43 | 96.17% | [95.58%, 96.76%] (±0.59%) | 155 |
| ResNet18 | With Augmentation | 44 | 95.65% | [95.03%, 96.28%] (±0.63%) | 176 |
| Random Forest (32x32) | Classical Baseline | 42 | 68.49% | [67.06%, 69.92%] (±1.43%) | 1276 |

## 2. Mean and Range per ResNet18 Version (Seeds 42, 43, 44)

| Version | Mean Test Acc | 95% CI (around Mean) | Range (Min – Max) |
|---|---:|---:|---:|
| No Augmentation | 94.32% | [93.61%, 95.03%] (±0.71%) | 94.05% – 94.59% (spread 0.54%) |
| With Augmentation | 96.12% | [95.53%, 96.72%] (±0.59%) | 95.65% – 96.54% (spread 0.89%) |

## 3. Per-Class Test Precision & Recall (ResNet18 With Augmentation, Seed 42)

- **Total errors:** `140 / 4050`

| Class ID | Class Name | Precision | Recall | Support |
|---:|---|---:|---:|---:|
| 0 | AnnualCrop | 0.9556 | 0.9556 | 450 |
| 1 | Forest | 0.9845 | 0.9911 | 450 |
| 2 | HerbaceousVegetation | 0.9329 | 0.9578 | 450 |
| 3 | Highway | 0.9185 | 0.9920 | 375 |
| 4 | Industrial | 0.9972 | 0.9627 | 375 |
| 5 | Pasture | 0.9498 | 0.9467 | 300 |
| 6 | PermanentCrop | 0.9404 | 0.9253 | 375 |
| 7 | Residential | 0.9955 | 0.9822 | 450 |
| 8 | River | 0.9833 | 0.9413 | 375 |
| 9 | SeaLake | 0.9933 | 0.9867 | 450 |
| - | **Macro Average** | **0.9651** | **0.9641** | **4050** |

## 4. Top 5 Most-Confused Class Pairs (Augmented ResNet18, Seed 42)

| Rank | True Class | Predicted As | Count |
|---:|---|---|---:|
| 1 | River | Highway | 15 |
| 2 | PermanentCrop | HerbaceousVegetation | 13 |
| 3 | HerbaceousVegetation | PermanentCrop | 12 |
| 4 | PermanentCrop | AnnualCrop | 11 |
| 5 | AnnualCrop | PermanentCrop | 9 |

## 5. Saved Figures
- Confusion matrix: `results/test_resnet18_aug_seed42_confusion.png`
- 16 misclassified test images: `results/test_misclassified_16.png`
