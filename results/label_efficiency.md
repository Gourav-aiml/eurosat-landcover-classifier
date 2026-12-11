# Label-Efficiency Study on EuroSAT (Test Accuracy vs. Training Size)

- **Epoch rule (ResNet18):** `max(10, ceil(600 / ceil(n_train / 64)))` so every run gets at least 600 optimizer steps.
- **Seeds:** `42, 43, 44` per point (100% pretrained reuses Step 5 `resnet18_aug_seed*` checkpoints).
- **Selection rule:** Best ResNet18 checkpoint chosen strictly by validation accuracy; test evaluated once per run.

| Model | Fraction | Train Images | Epochs (ResNet) | Mean Test Acc | Test Acc Range (Min – Max) | Mean Best Val Acc |
|---|---|---:|---:|---:|---:|---:|
| ResNet18 (Pretrained + Aug) | 1% | 191 | 200 | 86.12% | 85.93% – 86.27% | 85.21% |
| ResNet18 (Pretrained + Aug) | 5% | 947 | 40 | 91.37% | 90.72% – 91.83% | 91.04% |
| ResNet18 (Pretrained + Aug) | 10% | 1890 | 20 | 92.96% | 92.64% – 93.14% | 92.57% |
| ResNet18 (Pretrained + Aug) | 25% | 4727 | 10 | 93.12% | 92.49% – 93.88% | 92.46% |
| ResNet18 (Pretrained + Aug) | 100% | 18900 | 10 | 96.12% | 95.65% – 96.54% | 95.56% |
| ResNet18 (From Scratch + Aug) | 1% | 191 | 200 | 68.75% | 66.99% – 70.49% | 68.24% |
| ResNet18 (From Scratch + Aug) | 5% | 947 | 40 | 73.47% | 72.72% – 74.35% | 72.38% |
| ResNet18 (From Scratch + Aug) | 10% | 1890 | 20 | 77.05% | 76.59% – 77.48% | 75.16% |
| ResNet18 (From Scratch + Aug) | 25% | 4727 | 10 | 76.68% | 75.53% – 77.51% | 76.07% |
| ResNet18 (From Scratch + Aug) | 100% | 18900 | 10 | 88.35% | 87.04% – 89.95% | 87.01% |
| Random Forest (32x32 Pixels) | 1% | 191 | N/A (200 trees) | 45.49% | 45.28% – 45.80% | 46.02% |
| Random Forest (32x32 Pixels) | 5% | 947 | N/A (200 trees) | 57.90% | 57.51% – 58.12% | 56.90% |
| Random Forest (32x32 Pixels) | 10% | 1890 | N/A (200 trees) | 60.87% | 60.77% – 60.99% | 59.82% |
| Random Forest (32x32 Pixels) | 25% | 4727 | N/A (200 trees) | 64.51% | 64.25% – 64.81% | 63.90% |
| Random Forest (32x32 Pixels) | 100% | 18900 | N/A (200 trees) | 68.54% | 68.32% – 68.86% | 67.95% |
