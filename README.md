# EuroSAT Land-Cover Classifier

Classifying 64×64 Sentinel-2 satellite images (EuroSAT, RGB) into 10 land-cover
classes such as forest, river, highway and industrial, and studying how model
choice, training-set size and image corruptions affect accuracy.

**Status: work in progress**

## Done so far
- Project setup, reproducible seeds (42), GPU-enabled PyTorch
- Stratified 70/15/15 train/validation/test split (18,900 / 4,050 / 4,050)
- Random Forest baseline on 32×32 pixels: 100% train / 67.85% validation accuracy

## Planned
- ResNet18 (transfer learning) and comparison with the baseline
- Label-efficiency experiment (1%–100% of training data)
- Robustness to blur, noise, haze and brightness changes
- Grad-CAM explanations and error analysis

## Folder structure

```text
eurosat-landcover-classifier/
├── data/          # Downloaded EuroSAT dataset (ignored by Git)
├── notebooks/     # Exploratory notebooks
├── results/       # Saved figures, tables and evaluation outputs
├── src/           # Python source code
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies (PyTorch with CUDA 12.1):
   ```powershell
   pip install -r requirements.txt
   ```
3. Verify GPU availability:
   ```powershell
   python src/check_gpu.py
   ```

## Run the steps

```powershell
python src/explore_data.py     # download EuroSAT, save sample images and class counts
python src/make_split.py       # stratified train/val/test split
python src/baseline_rf.py      # Random Forest baseline
```