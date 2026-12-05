"""Classical ML baseline: Random Forest trained on flattened 32x32 RGB pixels."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torchvision.datasets import EuroSAT

from seed import set_seed

# Reproducibility seed and project paths
SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
SPLIT_PATH = RESULTS_DIR / "split_indices.json"


def extract_features(dataset: EuroSAT, indices: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Resize each image to 32x32, flatten RGB pixels into 1D vectors, and return (X, y)."""
    features = []
    labels = []

    for idx in indices:
        image, label = dataset[idx]

        # Resize 64x64 PIL image to 32x32, convert to float32 NumPy array, and flatten to 1D (3,072 numbers)
        resized = image.resize((32, 32))
        flat_pixels = np.asarray(resized, dtype=np.float32).flatten() / 255.0

        features.append(flat_pixels)
        labels.append(label)

    return np.array(features), np.array(labels)


def save_results_markdown(
    output_path: Path,
    classes: list[str],
    train_acc: float,
    val_acc: float,
    y_val: np.ndarray,
    y_val_pred: np.ndarray,
) -> None:
    """Save train/val accuracy and per-class precision/recall table to Markdown."""
    precision, recall, _, support = precision_recall_fscore_support(
        y_val,
        y_val_pred,
        labels=list(range(len(classes))),
        zero_division=0,
    )

    lines = [
        "# Random Forest Baseline Results (Validation Set Only)",
        "",
        "- **Model:** `RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)`",
        "- **Features:** Resized `32x32` RGB images flattened (`3,072` pixel features per image)",
        f"- **Seed:** `{SEED}`",
        f"- **Train Accuracy:** `{train_acc:.4f}` ({train_acc * 100:.2f}%)",
        f"- **Validation Accuracy:** `{val_acc:.4f}` ({val_acc * 100:.2f}%)",
        "",
        "## Per-Class Validation Precision & Recall",
        "",
        "| Class ID | Class Name | Precision | Recall | Support |",
        "|---:|---|---:|---:|---:|",
    ]

    for idx, name in enumerate(classes):
        lines.append(
            f"| {idx} | {name} | {precision[idx]:.4f} | {recall[idx]:.4f} | {support[idx]} |"
        )

    macro_p = float(np.mean(precision))
    macro_r = float(np.mean(recall))
    lines.append(
        f"| - | **Macro Average** | **{macro_p:.4f}** | **{macro_r:.4f}** | **{int(np.sum(support))}** |"
    )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_confusion_matrix(
    output_path: Path,
    classes: list[str],
    y_val: np.ndarray,
    y_val_pred: np.ndarray,
) -> None:
    """Plot and save the validation confusion matrix."""
    cm = confusion_matrix(y_val, y_val_pred, labels=list(range(len(classes))))

    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, values_format="d")
    ax.set_title("Random Forest Baseline — Validation Confusion Matrix")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Train Random Forest on flattened train pixels and evaluate on validation only."""
    set_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load only train and val indices from split_indices.json (never touch test while tuning)
    with SPLIT_PATH.open("r", encoding="utf-8") as f:
        split_data = json.load(f)
    train_idx = split_data["train"]
    val_idx = split_data["val"]

    print("Loading EuroSAT dataset...")
    dataset = EuroSAT(root=str(DATA_DIR), download=False)
    classes = dataset.classes

    print(f"Extracting 32x32 flattened features for {len(train_idx)} train and {len(val_idx)} val images...")
    X_train, y_train = extract_features(dataset, train_idx)
    X_val, y_val = extract_features(dataset, val_idx)
    print(f"Feature matrix shapes -> X_train: {X_train.shape}, X_val: {X_val.shape}")

    # Create a Random Forest with 200 trees, fixed seed, using all CPU cores (n_jobs=-1)
    model = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)

    print("Training Random Forest on train set...")
    # Train (fit) the 200 decision trees on the training images and labels
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)

    # Compare model predictions against true labels to get fraction correct (0.0 to 1.0)
    train_acc = accuracy_score(y_train, y_train_pred)
    val_acc = accuracy_score(y_val, y_val_pred)

    print(f"\nTrain Accuracy:      {train_acc:.4f} ({train_acc * 100:.2f}%)")
    print(f"Validation Accuracy: {val_acc:.4f} ({val_acc * 100:.2f}%)")

    md_path = RESULTS_DIR / "baseline_rf.md"
    cm_path = RESULTS_DIR / "baseline_rf_confusion.png"

    save_results_markdown(md_path, classes, train_acc, val_acc, y_val, y_val_pred)
    save_confusion_matrix(cm_path, classes, y_val, y_val_pred)

    print(f"Saved metrics report to:   {md_path}")
    print(f"Saved confusion matrix to: {cm_path}")


if __name__ == "__main__":
    main()
