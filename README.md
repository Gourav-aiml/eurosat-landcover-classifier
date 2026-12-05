# EuroSAT Land-Cover Classifier

A beginner-friendly deep learning project for classifying satellite images from the **EuroSAT (RGB)** dataset using PyTorch.

## Folder Structure

```text
eurosat-landcover-classifier/
├── data/               # Downloaded EuroSAT dataset (ignored by Git)
├── notebooks/          # Exploratory and walkthrough notebooks
├── results/            # Saved figures, tables, and evaluation outputs
├── src/                # Modular Python source code
├── .gitignore          # Files and folders excluded from Git
├── README.md           # Project overview and instructions
└── requirements.txt    # Python package dependencies
```

## Setup

1. Create and activate a Python virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies (including PyTorch with CUDA 12.1):
   ```powershell
   pip install -r requirements.txt
   ```
3. Verify GPU availability:
   ```powershell
   python src/check_gpu.py
   ```
4. Download EuroSAT and generate dataset summary outputs:
   ```powershell
   python src/explore_data.py
   ```
