"""Final, one-time evaluation of all trained models on the held-out EuroSAT test set."""

import json
import math
from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import EuroSAT

from baseline_rf import extract_features
from seed import set_seed
from train_resnet18 import (
    BATCH_SIZE,
    DATA_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODELS_DIR,
    NUM_CLASSES,
    RESULTS_DIR,
    SPLIT_PATH,
    build_model,
)

SEED = 42
SEEDS = [42, 43, 44]


def accuracy_ci_95(acc: float, n: int) -> tuple[float, float, float]:
    """Compute 95% normal-approximation confidence interval (low, high, margin) for accuracy."""
    se = math.sqrt((acc * (1.0 - acc)) / n)
    margin = 1.96 * se
    return max(0.0, acc - margin), min(1.0, acc + margin), margin


def load_checkpoint_model(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    """Build a 10-class ResNet18 and load saved weights from `checkpoint_path`."""
    model = build_model(num_classes=NUM_CLASSES)

    # Load saved weights dictionary onto `device`, apply them to `model`, and move `model` to `device`
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device)

    return model


def predict_resnet(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference on `loader` and return (y_true, y_pred) NumPy arrays."""
    # Switch model to evaluation mode (freezes BatchNorm / disables Dropout)
    model.eval()

    all_preds = []
    all_labels = []

    # Run inference without tracking gradients (faster and uses less GPU memory)
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.numpy())

    return np.concatenate(all_labels), np.concatenate(all_preds)


def evaluate_random_forest_on_test(
    raw_dataset: EuroSAT,
    train_idx: list[int],
    test_idx: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Re-run Random Forest baseline (seed 42, 32x32 pixels) on train and evaluate once on test."""
    print("Extracting 32x32 features for Random Forest (train -> test)...")
    X_train, y_train = extract_features(raw_dataset, train_idx)
    X_test, y_test = extract_features(raw_dataset, test_idx)

    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_test_pred = rf.predict(X_test)
    return y_test, y_test_pred


def save_confusion_matrix_plot(
    cm: np.ndarray,
    classes: list[str],
    output_path: Path,
) -> None:
    """Plot and save the confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, values_format="d")
    ax.set_title("ResNet18 (Augmented, Seed 42) — Test Confusion Matrix")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def get_top_confused_pairs(
    cm: np.ndarray,
    classes: list[str],
    top_k: int = 5,
) -> list[tuple[str, str, int]]:
    """Return top-k off-diagonal (true_class, pred_class, count) error pairs."""
    pairs = []
    num_classes = len(classes)
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and cm[i, j] > 0:
                pairs.append((classes[i], classes[j], int(cm[i, j])))
    pairs.sort(key=lambda item: item[2], reverse=True)
    return pairs[:top_k]


def save_misclassified_grid(
    raw_dataset: EuroSAT,
    test_idx: list[int],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
    output_path: Path,
    num_samples: int = 16,
) -> int:
    """Save a 4x4 grid of up to 16 misclassified test images with true and predicted labels."""
    wrong_positions = [i for i in range(len(y_true)) if y_true[i] != y_pred[i]]
    rng = random.Random(SEED)
    chosen = rng.sample(wrong_positions, min(num_samples, len(wrong_positions)))

    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    fig.suptitle(
        "ResNet18 (Augmented, Seed 42) — 16 Misclassified Test Images",
        fontsize=14,
        fontweight="bold",
    )

    for ax, pos in zip(axes.flat, chosen):
        image, _ = raw_dataset[test_idx[pos]]
        true_name = classes[int(y_true[pos])]
        pred_name = classes[int(y_pred[pos])]
        ax.imshow(image)
        ax.set_title(f"True: {true_name}\nPred: {pred_name}", fontsize=9)
        ax.axis("off")

    # Hide any unused panels if fewer than 16 errors exist
    for ax in list(axes.flat)[len(chosen) :]:
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return len(wrong_positions)


def save_test_results_markdown(
    output_path: Path,
    n_test: int,
    resnet_runs: list[dict],
    rf_result: dict,
    classes: list[str],
    y_true_aug42: np.ndarray,
    y_pred_aug42: np.ndarray,
    top_confused: list[tuple[str, str, int]],
    total_errors_aug42: int,
) -> None:
    """Write the complete one-time test evaluation report to Markdown."""
    lines = [
        "# Final Test Set Evaluation Results (4,050 Held-Out Images)",
        "",
        f"- **Test set size:** `{n_test}` images (from `results/split_indices.json`, evaluated once)",
        "- **95% Confidence Interval method:** Normal approximation `acc ± 1.96 * sqrt(acc * (1 - acc) / n)` with `n = 4050`",
        "",
        "## 1. Accuracy per Run",
        "",
        "| Model | Version | Seed | Test Accuracy | 95% CI | Errors / 4050 |",
        "|---|---|---:|---:|---:|---:|",
    ]

    for r in resnet_runs:
        lo, hi, margin = r["ci"]
        lines.append(
            f"| ResNet18 | {r['label']} | {r['seed']} | {r['acc'] * 100:.2f}% | "
            f"[{lo * 100:.2f}%, {hi * 100:.2f}%] (±{margin * 100:.2f}%) | {r['errors']} |"
        )

    rf_lo, rf_hi, rf_margin = rf_result["ci"]
    lines.append(
        f"| Random Forest (32x32) | Classical Baseline | {SEED} | {rf_result['acc'] * 100:.2f}% | "
        f"[{rf_lo * 100:.2f}%, {rf_hi * 100:.2f}%] (±{rf_margin * 100:.2f}%) | {rf_result['errors']} |"
    )

    lines.extend(
        [
            "",
            "## 2. Mean and Range per ResNet18 Version (Seeds 42, 43, 44)",
            "",
            "| Version | Mean Test Acc | 95% CI (around Mean) | Range (Min – Max) |",
            "|---|---:|---:|---:|",
        ]
    )

    for tag, label in [("noaug", "No Augmentation"), ("aug", "With Augmentation")]:
        accs = [r["acc"] for r in resnet_runs if r["version"] == tag]
        mean_acc = float(np.mean(accs))
        lo, hi, margin = accuracy_ci_95(mean_acc, n_test)
        min_acc, max_acc = float(np.min(accs)), float(np.max(accs))
        lines.append(
            f"| {label} | {mean_acc * 100:.2f}% | "
            f"[{lo * 100:.2f}%, {hi * 100:.2f}%] (±{margin * 100:.2f}%) | "
            f"{min_acc * 100:.2f}% – {max_acc * 100:.2f}% (spread {(max_acc - min_acc) * 100:.2f}%) |"
        )

    precision, recall, _, support = precision_recall_fscore_support(
        y_true_aug42,
        y_pred_aug42,
        labels=list(range(len(classes))),
        zero_division=0,
    )
    lines.extend(
        [
            "",
            "## 3. Per-Class Test Precision & Recall (ResNet18 With Augmentation, Seed 42)",
            "",
            f"- **Total errors:** `{total_errors_aug42} / {n_test}`",
            "",
            "| Class ID | Class Name | Precision | Recall | Support |",
            "|---:|---|---:|---:|---:|",
        ]
    )

    for idx, name in enumerate(classes):
        lines.append(
            f"| {idx} | {name} | {precision[idx]:.4f} | {recall[idx]:.4f} | {support[idx]} |"
        )
    lines.append(
        f"| - | **Macro Average** | **{float(np.mean(precision)):.4f}** | "
        f"**{float(np.mean(recall)):.4f}** | **{int(np.sum(support))}** |"
    )

    lines.extend(
        [
            "",
            "## 4. Top 5 Most-Confused Class Pairs (Augmented ResNet18, Seed 42)",
            "",
            "| Rank | True Class | Predicted As | Count |",
            "|---:|---|---|---:|",
        ]
    )
    for rank, (true_cls, pred_cls, count) in enumerate(top_confused, start=1):
        lines.append(f"| {rank} | {true_cls} | {pred_cls} | {count} |")

    lines.extend(
        [
            "",
            "## 5. Saved Figures",
            "- Confusion matrix: `results/test_resnet18_aug_seed42_confusion.png`",
            "- 16 misclassified test images: `results/test_misclassified_16.png`",
        ]
    )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Evaluate all 6 ResNet18 checkpoints and Random Forest baseline once on the test set."""
    set_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    with SPLIT_PATH.open("r", encoding="utf-8") as f:
        split_data = json.load(f)
    train_idx = split_data["train"]
    test_idx = split_data["test"]
    n_test = len(test_idx)

    test_transform = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    raw_dataset = EuroSAT(root=str(DATA_DIR), download=False)
    tensor_dataset = EuroSAT(root=str(DATA_DIR), download=False, transform=test_transform)
    classes = raw_dataset.classes

    test_loader = DataLoader(
        Subset(tensor_dataset, test_idx),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    resnet_runs = []
    aug42_y_true = None
    aug42_y_pred = None

    for tag, label in [("noaug", "No Augmentation"), ("aug", "With Augmentation")]:
        for seed in SEEDS:
            ckpt_path = MODELS_DIR / f"resnet18_{tag}_seed{seed}_best.pt"
            model = load_checkpoint_model(ckpt_path, device)
            y_true, y_pred = predict_resnet(model, test_loader, device)
            acc = accuracy_score(y_true, y_pred)
            errors = int(np.sum(y_true != y_pred))
            ci = accuracy_ci_95(acc, n_test)

            print(
                f"ResNet18 ({label:<17}, seed={seed}) -> "
                f"Test Acc: {acc * 100:.2f}% (95% CI: [{ci[0]*100:.2f}%, {ci[1]*100:.2f}%])"
            )
            resnet_runs.append(
                {
                    "version": tag,
                    "label": label,
                    "seed": seed,
                    "acc": acc,
                    "ci": ci,
                    "errors": errors,
                }
            )

            if tag == "aug" and seed == 42:
                aug42_y_true = y_true
                aug42_y_pred = y_pred

    # Evaluate Random Forest baseline once on test
    rf_y_true, rf_y_pred = evaluate_random_forest_on_test(raw_dataset, train_idx, test_idx)
    rf_acc = accuracy_score(rf_y_true, rf_y_pred)
    rf_ci = accuracy_ci_95(rf_acc, n_test)
    rf_result = {
        "acc": rf_acc,
        "ci": rf_ci,
        "errors": int(np.sum(rf_y_true != rf_y_pred)),
    }
    print(
        f"Random Forest (32x32, seed={SEED})          -> "
        f"Test Acc: {rf_acc * 100:.2f}% (95% CI: [{rf_ci[0]*100:.2f}%, {rf_ci[1]*100:.2f}%])"
    )

    # Compute 10x10 confusion matrix (rows = true class, columns = predicted class)
    cm = confusion_matrix(aug42_y_true, aug42_y_pred, labels=list(range(len(classes))))

    cm_path = RESULTS_DIR / "test_resnet18_aug_seed42_confusion.png"
    misclassified_path = RESULTS_DIR / "test_misclassified_16.png"
    results_md_path = RESULTS_DIR / "test_results.md"

    save_confusion_matrix_plot(cm, classes, cm_path)
    top_confused = get_top_confused_pairs(cm, classes, top_k=5)
    total_errors_aug42 = save_misclassified_grid(
        raw_dataset, test_idx, aug42_y_true, aug42_y_pred, classes, misclassified_path
    )
    save_test_results_markdown(
        results_md_path,
        n_test,
        resnet_runs,
        rf_result,
        classes,
        aug42_y_true,
        aug42_y_pred,
        top_confused,
        total_errors_aug42,
    )

    print(f"\nSaved test results report to: {results_md_path}")
    print(f"Saved confusion matrix to:    {cm_path}")
    print(f"Saved misclassified grid to:  {misclassified_path}")


if __name__ == "__main__":
    main()
