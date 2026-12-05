"""Compare ResNet18 without vs. with data augmentation across seeds 42, 43, and 44."""

import csv
import json
from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import EuroSAT

from seed import set_seed
from train_resnet18 import (
    BATCH_SIZE,
    DATA_DIR,
    EPOCHS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LEARNING_RATE,
    MODELS_DIR,
    NUM_CLASSES,
    RESULTS_DIR,
    SPLIT_PATH,
    build_model,
    evaluate,
    train_one_epoch,
)

SEEDS = [42, 43, 44]


class RandomRotate90:
    """Rotate a PIL image randomly by 0, 90, 180, or 270 degrees (no black borders)."""

    def __call__(self, img):
        angle = random.choice([0, 90, 180, 270])
        return img.rotate(angle) if angle != 0 else img


def build_transforms(use_augmentation: bool) -> tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, val_transform) with optional training-only augmentation."""
    if use_augmentation:
        train_transform = transforms.Compose(
            [
                transforms.Resize((64, 64)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                RandomRotate90(),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    else:
        # Baseline (no augmentation): resize, convert to tensor, and normalize
        train_transform = transforms.Compose(
            [
                transforms.Resize((64, 64)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    val_transform = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    return train_transform, val_transform


def build_dataloaders(
    seed: int,
    use_augmentation: bool,
    batch_size: int = BATCH_SIZE,
) -> tuple[DataLoader, DataLoader]:
    """Load train and validation DataLoaders from split_indices.json (test untouched)."""
    with SPLIT_PATH.open("r", encoding="utf-8") as f:
        split_data = json.load(f)

    # Never touch split_data["test"] while tuning/comparing
    train_idx = split_data["train"]
    val_idx = split_data["val"]

    train_transform, val_transform = build_transforms(use_augmentation=use_augmentation)

    train_dataset = EuroSAT(root=str(DATA_DIR), download=False, transform=train_transform)
    val_dataset = EuroSAT(root=str(DATA_DIR), download=False, transform=val_transform)

    train_subset = Subset(train_dataset, train_idx)
    val_subset = Subset(val_dataset, val_idx)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader


def save_run_curves(history: list[dict], title: str, output_path: Path) -> None:
    """Save loss and accuracy curves for one training run."""
    epochs = [row["epoch"] for row in history]
    train_losses = [row["train_loss"] for row in history]
    val_losses = [row["val_loss"] for row in history]
    train_accs = [row["train_acc"] * 100 for row in history]
    val_accs = [row["val_acc"] * 100 for row in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, train_losses, marker="o", label="Train Loss")
    ax1.plot(epochs, val_losses, marker="o", label="Val Loss")
    ax1.set_title(f"{title} — Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, train_accs, marker="o", label="Train Accuracy")
    ax2.plot(epochs, val_accs, marker="o", label="Val Accuracy")
    ax2.set_title(f"{title} — Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_experiment(seed: int, use_augmentation: bool, device: torch.device) -> dict:
    """Train ResNet18 for one (version, seed) pair and save distinct logs, weights, and curves."""
    set_seed(seed)
    tag = "aug" if use_augmentation else "noaug"
    run_name = f"resnet18_{tag}_seed{seed}"

    train_loader, val_loader = build_dataloaders(seed=seed, use_augmentation=use_augmentation)
    model = build_model(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0
    best_epoch = 0
    best_model_path = MODELS_DIR / f"{run_name}_best.pt"
    log_path = RESULTS_DIR / f"{run_name}_log.csv"
    curves_path = RESULTS_DIR / f"{run_name}_curves.png"

    print(f"\n=== Running {run_name} (epochs={EPOCHS}, lr={LEARNING_RATE}) ===")
    history = []
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )

        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), best_model_path)
            marker = "  <-- saved best"

        print(
            f"[{run_name}] Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc * 100:6.2f}% | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc * 100:6.2f}%{marker}"
        )

    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]
        )
        writer.writeheader()
        writer.writerows(history)

    label = "With Augmentation" if use_augmentation else "No Augmentation"
    save_run_curves(history, f"ResNet18 ({label}, seed={seed})", curves_path)

    final_row = history[-1]
    return {
        "version": tag,
        "label": label,
        "seed": seed,
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "final_train_acc": final_row["train_acc"],
        "final_val_acc": final_row["val_acc"],
        "final_gap": final_row["train_acc"] - final_row["val_acc"],
        "history": history,
        "log_path": log_path.name,
        "curves_path": curves_path.name,
    }


def save_comparison_curves(all_results: list[dict], output_path: Path) -> None:
    """Plot average validation accuracy and loss curves for No Augmentation vs. With Augmentation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs = list(range(1, EPOCHS + 1))

    for tag, label, color in [("noaug", "No Augmentation", "tab:blue"), ("aug", "With Augmentation", "tab:orange")]:
        runs = [r for r in all_results if r["version"] == tag]
        val_losses = np.array([[row["val_loss"] for row in r["history"]] for r in runs])
        val_accs = np.array([[row["val_acc"] * 100 for row in r["history"]] for r in runs])

        for idx, r in enumerate(runs):
            ax1.plot(epochs, val_losses[idx], color=color, alpha=0.25, linewidth=1.2)
            ax2.plot(epochs, val_accs[idx], color=color, alpha=0.25, linewidth=1.2)

        ax1.plot(epochs, val_losses.mean(axis=0), color=color, marker="o", linewidth=2.2, label=f"{label} (mean)")
        ax2.plot(epochs, val_accs.mean(axis=0), color=color, marker="o", linewidth=2.2, label=f"{label} (mean)")

    ax1.set_title("Validation Loss (3-seed mean & individual runs)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_title("Validation Accuracy (3-seed mean & individual runs)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_comparison_markdown(all_results: list[dict], output_path: Path) -> None:
    """Save summary comparison table (mean, range, final train/val gap) to Markdown."""
    lines = [
        "# Data Augmentation Experiment (ResNet18, Validation Set Only)",
        "",
        "- **Settings (identical across all runs):** `ResNet18 (ImageNet weights)`, `64x64`, `batch_size=64`, `AdamW(lr=1e-3)`, `CrossEntropyLoss`, `10 epochs`, `seeds=[42, 43, 44]`",
        "- **Test set:** Not touched",
        "",
        "## Version Summary (Across Seeds 42, 43, 44)",
        "",
        "| Version | Mean Best Val Acc | Best Val Acc Range (Min – Max) | Mean Final-Epoch Train/Val Gap |",
        "|---|---:|---:|---:|",
    ]

    for tag, label in [("noaug", "No Augmentation"), ("aug", "With Augmentation")]:
        runs = [r for r in all_results if r["version"] == tag]
        best_accs = [r["best_val_acc"] * 100 for r in runs]
        gaps = [r["final_gap"] * 100 for r in runs]
        mean_best = float(np.mean(best_accs))
        min_best = float(np.min(best_accs))
        max_best = float(np.max(best_accs))
        mean_gap = float(np.mean(gaps))
        lines.append(
            f"| {label} | {mean_best:.2f}% | {min_best:.2f}% – {max_best:.2f}% (spread {max_best - min_best:.2f}%) | {mean_gap:+.2f} pp |"
        )

    lines.extend(
        [
            "",
            "## Individual Runs",
            "",
            "| Version | Seed | Best Val Acc | Best Epoch | Final Train Acc | Final Val Acc | Final Train–Val Gap | Log File |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )

    for r in all_results:
        lines.append(
            f"| {r['label']} | {r['seed']} | {r['best_val_acc'] * 100:.2f}% | {r['best_epoch']} | "
            f"{r['final_train_acc'] * 100:.2f}% | {r['final_val_acc'] * 100:.2f}% | "
            f"{r['final_gap'] * 100:+.2f} pp | `{r['log_path']}` |"
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run no-augmentation and augmented ResNet18 for seeds 42, 43, and 44."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    all_results = []
    for use_aug in [False, True]:
        for seed in SEEDS:
            result = run_experiment(seed=seed, use_augmentation=use_aug, device=device)
            all_results.append(result)

    comparison_md = RESULTS_DIR / "augmentation_comparison.md"
    comparison_curves = RESULTS_DIR / "augmentation_comparison_curves.png"
    save_comparison_markdown(all_results, comparison_md)
    save_comparison_curves(all_results, comparison_curves)

    print(f"\nSaved comparison report to: {comparison_md}")
    print(f"Saved comparison curves to: {comparison_curves}")


if __name__ == "__main__":
    main()
