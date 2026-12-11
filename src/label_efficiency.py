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
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import models
from torchvision.datasets import EuroSAT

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


class CachedImageDataset(Dataset):
    """Wrap preloaded PIL images in RAM so multi-epoch runs avoid repeated JPEG disk reads."""

    def __init__(self, images: list, targets: list[int], transform=None) -> None:
        self.images = images
        self.targets = targets
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img = self.images[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[idx]


def preload_eurosat_images(raw_dataset: EuroSAT) -> tuple[list, list[int]]:
    """Load all 27,000 64x64 RGB PIL images into RAM once (~330 MB)."""
    images = []
    targets = list(raw_dataset.targets)
    for idx in range(len(raw_dataset)):
        img, _ = raw_dataset[idx]
        images.append(img.copy())
    return images, targets


def build_eval_tensor_dataset(
    images: list,
    targets: list[int],
    indices: list[int],
    eval_transform,
) -> TensorDataset:
    """Precompute deterministic normalized tensors once for fast validation/test evaluation."""
    xs = torch.stack([eval_transform(images[i]) for i in indices])  # [N, 3, 64, 64]
    ys = torch.tensor([targets[i] for i in indices], dtype=torch.long)  # [N]
    return TensorDataset(xs, ys)


def extract_rf_features(images: list) -> np.ndarray:
    """Resize preloaded PIL images to 32x32 and flatten RGB pixels for Random Forest."""
    features = [
        np.asarray(img.resize((32, 32)), dtype=np.float32).flatten() / 255.0
        for img in images
    ]
    return np.array(features)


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

    # Build stratified nested subsets by taking the first k items from each shuffled class list
    for frac in fractions:
        key = f"{int(round(frac * 100))}%"
        subset: list[int] = []
        for cls_indices in by_class.values():
            k = max(1, round(len(cls_indices) * frac))
            subset.extend(cls_indices[:k])
        subsets[key] = subset

    return subsets


def build_resnet18(pretrained: bool, num_classes: int = NUM_CLASSES) -> nn.Module:
    """Create a 10-class ResNet18 either with ImageNet weights or from scratch (weights=None)."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def build_train_loader(
    images: list,
    targets: list[int],
    train_idx: list[int],
    seed: int,
    batch_size: int = BATCH_SIZE,
) -> DataLoader:
    """Build an augmented, reproducibly shuffled training DataLoader."""
    train_transform, _ = build_transforms(use_augmentation=True)
    train_dataset = CachedImageDataset(images, targets, transform=train_transform)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        Subset(train_dataset, train_idx),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )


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
    images: list,
    targets: list[int],
    train_idx: list[int],
    val_loader: DataLoader,
    test_loader: DataLoader,
    seed: int,
    epochs: int,
    device: torch.device,
) -> dict:
    """Train ResNet18 on a subset (or resume if finished), select best by val acc, eval test once."""
    set_seed(seed)
    pct_tag = frac_key.replace("%", "pct")
    run_name = f"le_{model_key}_{pct_tag}_seed{seed}"
    ckpt_path = MODELS_DIR / f"{run_name}_best.pt"
    log_path = RESULTS_DIR / f"{run_name}_log.csv"

    criterion = nn.CrossEntropyLoss()
    model = build_resnet18(pretrained=pretrained).to(device)

    # Resume safely if this exact run already completed all epochs before a restart
    if log_path.exists() and ckpt_path.exists():
        with log_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if len(rows) == epochs:
            best_row = max(rows, key=lambda r: float(r["val_acc"]))
            best_val_acc = float(best_row["val_acc"])
            best_epoch = int(best_row["epoch"])
            best_state = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(best_state)
            _, test_acc = evaluate_resnet(model, test_loader, criterion, device)
            print(
                f"[{run_name}] (resumed) Best Val Acc: {best_val_acc * 100:.2f}% "
                f"(Ep {best_epoch}) -> Test Acc: {test_acc * 100:.2f}%"
            )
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

    train_loader = build_train_loader(images, targets, train_idx, seed=seed)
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
    test_loader: DataLoader,
    seed: int,
    device: torch.device,
) -> dict:
    """Reuse existing Step 5 augmented ResNet18 100% checkpoint and log without overwriting."""
    ckpt_path = MODELS_DIR / f"resnet18_aug_seed{seed}_best.pt"
    log_path = RESULTS_DIR / f"resnet18_aug_seed{seed}_log.csv"

    with log_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    best_val_acc = max(float(r["val_acc"]) for r in rows)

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

    if log_path.exists():
        with log_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if len(rows) == 1:
            val_acc = float(rows[0]["val_acc"])
            test_acc = float(rows[0]["test_acc"])
            print(f"[{run_name}] (resumed) Val Acc: {val_acc * 100:.2f}% -> Test Acc: {test_acc * 100:.2f}%")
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

    print("Preloading EuroSAT 64x64 images into RAM...")
    raw_dataset = EuroSAT(root=str(DATA_DIR), download=False)
    images, targets = preload_eurosat_images(raw_dataset)
    y_all = np.array(targets)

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

    print("Precomputing deterministic val/test tensors...")
    _, eval_transform = build_transforms(use_augmentation=True)
    val_tensor_ds = build_eval_tensor_dataset(images, targets, val_idx, eval_transform)
    test_tensor_ds = build_eval_tensor_dataset(images, targets, test_idx, eval_transform)
    val_loader = DataLoader(
        val_tensor_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available()
    )
    test_loader = DataLoader(
        test_tensor_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available()
    )

    print("Extracting 32x32 RGB features for Random Forest...")
    X_all = extract_rf_features(images)

    all_results: list[dict] = []

    # Loop over every fraction and every seed for all 3 models
    for frac_key, sub_train_idx in subsets.items():
        epochs = compute_epochs(len(sub_train_idx))
        for seed in SEEDS:
            if frac_key == "100%":
                pre_res = reuse_pretrained_100_run(test_loader, seed, device)
            else:
                pre_res = run_resnet_experiment(
                    "resnet18_pretrained",
                    True,
                    frac_key,
                    images,
                    targets,
                    sub_train_idx,
                    val_loader,
                    test_loader,
                    seed,
                    epochs,
                    device,
                )
            all_results.append(pre_res)

            scr_res = run_resnet_experiment(
                "resnet18_scratch",
                False,
                frac_key,
                images,
                targets,
                sub_train_idx,
                val_loader,
                test_loader,
                seed,
                epochs,
                device,
            )
            all_results.append(scr_res)

            rf_res = run_rf_experiment(
                X_all, y_all, frac_key, sub_train_idx, val_idx, test_idx, seed
            )
            all_results.append(rf_res)

    save_label_efficiency_outputs(all_results)


if __name__ == "__main__":
    main()
