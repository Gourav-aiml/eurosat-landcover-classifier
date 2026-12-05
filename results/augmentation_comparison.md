# Data Augmentation Experiment (ResNet18, Validation Set Only)

- **Settings (identical across all runs):** `ResNet18 (ImageNet weights)`, `64x64`, `batch_size=64`, `AdamW(lr=1e-3)`, `CrossEntropyLoss`, `10 epochs`, `seeds=[42, 43, 44]`
- **Test set:** Not touched

## Version Summary (Across Seeds 42, 43, 44)

| Version | Mean Best Val Acc | Best Val Acc Range (Min – Max) | Mean Final-Epoch Train/Val Gap |
|---|---:|---:|---:|
| No Augmentation | 94.51% | 93.90% – 95.48% (spread 1.58%) | +5.73 pp |
| With Augmentation | 95.56% | 95.19% – 95.75% (spread 0.57%) | +1.43 pp |

## Individual Runs

| Version | Seed | Best Val Acc | Best Epoch | Final Train Acc | Final Val Acc | Final Train–Val Gap | Log File |
|---|---:|---:|---:|---:|---:|---:|---|
| No Augmentation | 42 | 95.48% | 9 | 97.78% | 92.99% | +4.79 pp | `resnet18_noaug_seed42_log.csv` |
| No Augmentation | 43 | 94.15% | 3 | 97.71% | 91.75% | +5.96 pp | `resnet18_noaug_seed43_log.csv` |
| No Augmentation | 44 | 93.90% | 6 | 98.13% | 91.68% | +6.45 pp | `resnet18_noaug_seed44_log.csv` |
| With Augmentation | 42 | 95.75% | 9 | 95.61% | 94.57% | +1.05 pp | `resnet18_aug_seed42_log.csv` |
| With Augmentation | 43 | 95.73% | 6 | 95.35% | 95.38% | -0.03 pp | `resnet18_aug_seed43_log.csv` |
| With Augmentation | 44 | 95.19% | 5 | 95.45% | 92.17% | +3.28 pp | `resnet18_aug_seed44_log.csv` |
