"""Label-efficiency study comparing Pretrained ResNet18, Scratch ResNet18, and Random Forest."""

import csv
import json
import math
from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import models
from torchvision.datasets import EuroSAT

from baseline_rf import extract_features
from seed import set_seed
from train_resnet18 import (
    BATCH_SIZE,
    DATA_DIR,
    LEARNING_RATE,
    MODELS_DIR,
    NUM_CLASSES,
    RESULTS_DIR,
    SPLIT_PATH,
)
from train_resnet18_aug import build_transforms

SPLIT_SEED = 42
SEEDS = [42, 43, 44]
FRACTIONS = [0.01, 0.05, 0.10, 0.25, 1.00]
MIN_OPTIMIZER_STEPS = 600
BASE_EPOCHS = 10


def compute_epochs(num_train_samples: int, batch_size: int = BATCH_SIZE) -> int:
    """Compute epochs so every run gets at least 600 optimizer steps and at least 10 epochs."""
    steps_per_epoch = math.ceil(num_train_samples / batch_size)
    return max(BASE_EPOCHS, math.ceil(MIN_OPTIMIZER_STEPS / steps_per_epoch))


def build_nested_subsets(
    train_idx: list[int],
    targets: list[int],
    fractions: list[float],
    seed: int = SPLIT_SEED,
) -> dict[str, list[int]]:
    """Build stratified, strictly nested training subsets (1% subset ⊂ 5% ⊂ ... ⊂ 100%)."""
    by_class: dict[int, list[int]] = {}
    for idx in train_idx:
        label = targets[idx]
        by_class.setdefault(label, []).append(idx)

    # Shuffle each class once with a fixed seed so smaller slices stay inside larger slices
    rng = random.Random(seed)
    for cls_indices in by_class.values():
        rng.shuffle(cls_indices)

    subsets: dict[str, list[int]] = {}

    # TODO 1: Build each stratified, nested subset in `subsets` for every `frac` in `fractions`.
    # Hint:
    #   - Loop `for frac in fractions:` and make a key like `key = f"{int(round(frac * 100))}%"`
    #   - Start an empty list `subset = []`
    #   - For each `cls_indices` in `by_class.values()`:
    #       take `k = max(1, round(len(cls_indices) * frac))` items from the front (`cls_indices[:k]`)
    #       and extend `subset`
    #   - Store `subsets[key] = subset`
    pass

    return subsets


def build_resnet18(pretrained: bool, num_classes: int = NUM_CLASSES) -> nn.Module:
    """Create a 10-class ResNet18 either with ImageNet weights or from scratch (weights=None)."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def build_loaders(
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
    seed: int,
    batch_size: int = BATCH_SIZE,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build train (augmented), val (clean), and test (clean) DataLoaders."""
    train_transform, eval_transform = build_transforms(use_augmentation=True)

    train_dataset = EuroSAT(root=str(DATA_DIR), download=False, transform=train_transform)
    eval_dataset = EuroSAT(root=str(DATA_DIR), download=False, transform=eval_transform)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        Subset(train_dataset, train_idx),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )
    val_loader = DataLoader(
        Subset(eval_dataset, val_idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        Subset(eval_dataset, test_idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, test_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Run one training epoch and return (average_loss, accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)                          # [B, 3, 64, 64]
        labels = labels.to(device)                          # [B]

        optimizer.zero_grad()
        outputs = model(images)                             # [B, 10]
        loss = criterion(outputs, labels)                   # [] (scalar)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)                       # [B]
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def evaluate_resnet(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate a ResNet18 model on val or test data without tracking gradients."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)                      # [B, 3, 64, 64]
            labels = labels.to(device)                      # [B]

            outputs = model(images)                         # [B, 10]
            loss = criterion(outputs, labels)               # [] (scalar)

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)                   # [B]
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def run_resnet_experiment(
    model_key: str,
    pretrained: bool,
    frac_key: str,
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
    seed: int,
    epochs: int,
    device: torch.device,
) -> dict:
    """Train ResNet18 on a subset, select best checkpoint by val acc, and evaluate once on test."""
    set_seed(seed)
    pct_tag = frac_key.replace("%", "pct")
    run_name = f"le_{model_key}_{pct_tag}_seed{seed}"
    ckpt_path = MODELS_DIR / f"{run_name}_best.pt"
    log_path = RESULTS_DIR / f"{run_name}_log.csv"

    train_loader, val_loader, test_loader = build_loaders(train_idx, val_idx, test_idx, seed=seed)
    model = build_resnet18(pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0
    best_epoch = 0
    history = []

    print(
        f"\n=== {run_name} | n_train={len(train_idx)} | epochs={epochs} | "
        f"steps={epochs * math.ceil(len(train_idx) / BATCH_SIZE)} ==="
    )
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate_resnet(model, val_loader, criterion, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)

        if epoch == 1 or epoch == epochs or epoch % 10 == 0:
            print(
                f"[{run_name}] Ep {epoch:03d}/{epochs:03d} | "
                f"Train Acc: {train_acc * 100:6.2f}% | Val Acc: {val_acc * 100:6.2f}%"
            )

    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]
        )
        writer.writeheader()
        writer.writerows(history)

    # Load best validation checkpoint and evaluate once on test
    best_state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_state)
    _, test_acc = evaluate_resnet(model, test_loader, criterion, device)
    print(f"[{run_name}] Best Val Acc: {best_val_acc * 100:.2f}% (Ep {best_epoch}) -> Test Acc: {test_acc * 100:.2f}%")

    return {
        "model": model_key,
        "fraction": frac_key,
        "n_train": len(train_idx),
        "seed": seed,
        "epochs": epochs,
        "best_val_acc": best_val_acc,
        "test_acc": test_acc,
        "log_file": log_path.name,
    }


def reuse_pretrained_100_run(
    test_idx: list[int],
    val_idx: list[int],
    seed: int,
    device: torch.device,
) -> dict:
    """Reuse existing Step 5 augmented ResNet18 100% checkpoint and log without overwriting."""
    ckpt_path = MODELS_DIR / f"resnet18_aug_seed{seed}_best.pt"
    log_path = RESULTS_DIR / f"resnet18_aug_seed{seed}_log.csv"

    with log_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    best_val_acc = max(float(r["val_acc"]) for r in rows)

    _, val_loader, test_loader = build_loaders([], val_idx, test_idx, seed=seed)
    del val_loader
    model = build_resnet18(pretrained=True).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    _, test_acc = evaluate_resnet(model, test_loader, nn.CrossEntropyLoss(), device)
    print(f"[reused 100% pretrained seed={seed}] Best Val Acc: {best_val_acc * 100:.2f}% -> Test Acc: {test_acc * 100:.2f}%")

    return {
        "model": "resnet18_pretrained",
        "fraction": "100%",
        "n_train": 18900,
        "seed": seed,
        "epochs": BASE_EPOCHS,
        "best_val_acc": best_val_acc,
        "test_acc": test_acc,
        "log_file": log_path.name,
    }


def run_rf_experiment(
    X_all: np.ndarray,
    y_all: np.ndarray,
    frac_key: str,
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
    seed: int,
) -> dict:
    """Train Random Forest on 32x32 flattened subset features and log val + test accuracy."""
    pct_tag = frac_key.replace("%", "pct")
    run_name = f"le_rf_{pct_tag}_seed{seed}"
    log_path = RESULTS_DIR / f"{run_name}_log.csv"

    rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    rf.fit(X_all[train_idx], y_all[train_idx])

    val_acc = accuracy_score(y_all[val_idx], rf.predict(X_all[val_idx]))
    test_acc = accuracy_score(y_all[test_idx], rf.predict(X_all[test_idx]))

    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["fraction", "n_train", "seed", "val_acc", "test_acc"])
        writer.writeheader()
        writer.writerow(
            {
                "fraction": frac_key,
                "n_train": len(train_idx),
                "seed": seed,
                "val_acc": val_acc,
                "test_acc": test_acc,
            }
        )

    print(f"[{run_name}] n_train={len(train_idx)} | Val Acc: {val_acc * 100:.2f}% -> Test Acc: {test_acc * 100:.2f}%")
    return {
        "model": "random_forest",
        "fraction": frac_key,
        "n_train": len(train_idx),
        "seed": seed,
        "epochs": 0,
        "best_val_acc": val_acc,
        "test_acc": test_acc,
        "log_file": log_path.name,
    }


def save_label_efficiency_outputs(all_results: list[dict]) -> None:
    """Save raw runs CSV, Markdown summary table (mean & range), and log-scale shaded plot."""
    runs_csv = RESULTS_DIR / "label_efficiency_runs.csv"
    with runs_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["model", "fraction", "n_train", "seed", "epochs", "best_val_acc", "test_acc", "log_file"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    model_specs = [
        ("resnet18_pretrained", "ResNet18 (Pretrained + Aug)", "tab:blue"),
        ("resnet18_scratch", "ResNet18 (From Scratch + Aug)", "tab:orange"),
        ("random_forest", "Random Forest (32x32 Pixels)", "tab:green"),
    ]
    frac_keys = [f"{int(round(f * 100))}%" for f in FRACTIONS]

    lines = [
        "# Label-Efficiency Study on EuroSAT (Test Accuracy vs. Training Size)",
        "",
        f"- **Epoch rule (ResNet18):** `max({BASE_EPOCHS}, ceil({MIN_OPTIMIZER_STEPS} / ceil(n_train / {BATCH_SIZE})))` so every run gets at least {MIN_OPTIMIZER_STEPS} optimizer steps.",
        "- **Seeds:** `42, 43, 44` per point (100% pretrained reuses Step 5 `resnet18_aug_seed*` checkpoints).",
        "- **Selection rule:** Best ResNet18 checkpoint chosen strictly by validation accuracy; test evaluated once per run.",
        "",
        "| Model | Fraction | Train Images | Epochs (ResNet) | Mean Test Acc | Test Acc Range (Min – Max) | Mean Best Val Acc |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for model_key, label, color in model_specs:
        xs, means, mins, maxs = [], [], [], []
        for frac_key in frac_keys:
            rows = [r for r in all_results if r["model"] == model_key and r["fraction"] == frac_key]
            n_train = rows[0]["n_train"]
            epochs = rows[0]["epochs"]
            test_accs = [r["test_acc"] * 100 for r in rows]
            val_accs = [r["best_val_acc"] * 100 for r in rows]

            mean_t = float(np.mean(test_accs))
            min_t = float(np.min(test_accs))
            max_t = float(np.max(test_accs))
            mean_v = float(np.mean(val_accs))

            xs.append(n_train)
            means.append(mean_t)
            mins.append(min_t)
            maxs.append(max_t)

            epoch_str = str(epochs) if epochs > 0 else "N/A (200 trees)"
            lines.append(
                f"| {label} | {frac_key} | {n_train} | {epoch_str} | "
                f"{mean_t:.2f}% | {min_t:.2f}% – {max_t:.2f}% | {mean_v:.2f}% |"
            )

        ax.plot(xs, means, marker="o", linewidth=2.2, color=color, label=label)
        ax.fill_between(xs, mins, maxs, color=color, alpha=0.18)

    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{k}\n({x:,})" for k, x in zip(frac_keys, xs)])
    ax.set_title("EuroSAT Label Efficiency (Mean Test Accuracy & Min–Max Range, 3 Seeds)")
    ax.set_xlabel("Training Set Size (log scale)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()

    plot_path = RESULTS_DIR / "label_efficiency_plot.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    md_path = RESULTS_DIR / "label_efficiency.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved summary table to: {md_path}")
    print(f"Saved plot to:          {plot_path}")


def main() -> None:
    """Create nested subsets, run label-efficiency experiments, and save summary outputs."""
    set_seed(SPLIT_SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    with SPLIT_PATH.open("r", encoding="utf-8") as f:
        split_data = json.load(f)
    train_idx = split_data["train"]
    val_idx = split_data["val"]
    test_idx = split_data["test"]

    raw_dataset = EuroSAT(root=str(DATA_DIR), download=False)
    targets = list(raw_dataset.targets)

    subsets = build_nested_subsets(train_idx, targets, FRACTIONS, seed=SPLIT_SEED)
    subset_payload = {
        "seed": SPLIT_SEED,
        "fractions": FRACTIONS,
        "counts": {k: len(v) for k, v in subsets.items()},
        "subsets": subsets,
    }
    subset_path = RESULTS_DIR / "subset_indices.json"
    with subset_path.open("w", encoding="utf-8") as f:
        json.dump(subset_payload, f, indent=2)
    print(f"Saved nested subsets to: {subset_path} -> {subset_payload['counts']}")

    # Pre-extract 32x32 RGB features once for Random Forest across all 27,000 images
    print("Pre-extracting 32x32 RGB features for Random Forest...")
    X_all, y_all = extract_features(raw_dataset, list(range(len(raw_dataset))))

    all_results: list[dict] = []

    # TODO 2: Loop over each fraction key in `subsets` and each `seed` in `SEEDS` (42, 43, 44).
    # Hint:
    #   For each `(frac_key, seed)`:
    #     1. Get `sub_train_idx = subsets[frac_key]` and `epochs = compute_epochs(len(sub_train_idx))`.
    #     2. Pretrained ResNet18: if `frac_key == "100%"`, call `reuse_pretrained_100_run(test_idx, val_idx, seed, device)`
    #        and append; else call `run_resnet_experiment("resnet18_pretrained", True, frac_key, sub_train_idx, val_idx, test_idx, seed, epochs, device)` and append.
    #     3. Scratch ResNet18: call `run_resnet_experiment("resnet18_scratch", False, frac_key, sub_train_idx, val_idx, test_idx, seed, epochs, device)` and append.
    #     4. Random Forest: call `run_rf_experiment(X_all, y_all, frac_key, sub_train_idx, val_idx, test_idx, seed)` and append.
    pass

    save_label_efficiency_outputs(all_results)


if __name__ == "__main__":
    main()
