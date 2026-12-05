"""Fine-tune a pretrained ResNet18 on EuroSAT (RGB) using train/val splits only."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import models, transforms
from torchvision.datasets import EuroSAT

from seed import set_seed

# Reproducibility seed, hyperparameters, and project paths
SEED = 42
BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 1e-3
NUM_CLASSES = 10

# Standard ImageNet channel means and standard deviations (for RGB)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"
SPLIT_PATH = RESULTS_DIR / "split_indices.json"


def build_dataloaders(
    batch_size: int = BATCH_SIZE,
) -> tuple[DataLoader, DataLoader]:
    """Load EuroSAT with ImageNet normalization and return train and val DataLoaders."""
    with SPLIT_PATH.open("r", encoding="utf-8") as f:
        split_data = json.load(f)

    # Use train and val splits only — never touch split_data["test"] while tuning
    train_idx = split_data["train"]
    val_idx = split_data["val"]

    # No data augmentation yet: resize/keep 64x64, convert to Tensor (0..1), normalize
    transform = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    dataset = EuroSAT(root=str(DATA_DIR), download=False, transform=transform)
    train_subset = Subset(dataset, train_idx)
    val_subset = Subset(dataset, val_idx)

    generator = torch.Generator().manual_seed(SEED)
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


def build_model(num_classes: int = NUM_CLASSES) -> nn.Module:
    """Load ImageNet-pretrained ResNet18 and replace the final classification head."""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # Read how many features enter the final linear layer (512 for ResNet18) and swap it for 10 classes
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Train the model for one epoch and return (average_loss, accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        # 1) Clear old gradients from the previous batch
        optimizer.zero_grad()
        # 2) Forward pass: predict raw class scores (logits) for this batch
        outputs = model(images)
        # 3) Compute how wrong the predictions are
        loss = criterion(outputs, labels)
        # 4) Backward pass: compute gradients (how each weight contributed to the loss)
        loss.backward()
        # 5) Update weights using the gradients
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate the model on the validation set and return (average_loss, accuracy)."""
    # Put model in evaluation mode (freezes BatchNorm running stats and disables Dropout)
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    # Disable gradient tracking during validation to save GPU memory and speed up inference
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def save_training_curves(history: list[dict], output_path: Path) -> None:
    """Plot train vs. validation loss and accuracy curves across epochs."""
    epochs = [row["epoch"] for row in history]
    train_losses = [row["train_loss"] for row in history]
    val_losses = [row["val_loss"] for row in history]
    train_accs = [row["train_acc"] * 100 for row in history]
    val_accs = [row["val_acc"] * 100 for row in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, train_losses, marker="o", label="Train Loss")
    ax1.plot(epochs, val_losses, marker="o", label="Val Loss")
    ax1.set_title("ResNet18 — Loss per Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, train_accs, marker="o", label="Train Accuracy")
    ax2.plot(epochs, val_accs, marker="o", label="Val Accuracy")
    ax2.set_title("ResNet18 — Accuracy per Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Fine-tune ResNet18 for 10 epochs, log metrics, and save best checkpoint."""
    set_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader = build_dataloaders(batch_size=BATCH_SIZE)
    model = build_model(num_classes=NUM_CLASSES).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0
    best_model_path = MODELS_DIR / "resnet18_best.pt"
    log_path = RESULTS_DIR / "resnet18_log.csv"
    curves_path = RESULTS_DIR / "resnet18_curves.png"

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
            torch.save(model.state_dict(), best_model_path)
            marker = "  <-- saved best"

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc * 100:6.2f}% | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc * 100:6.2f}%{marker}"
        )

    # Save epoch-by-epoch metrics to CSV
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]
        )
        writer.writeheader()
        writer.writerows(history)

    save_training_curves(history, curves_path)
    print(f"\nBest Validation Accuracy: {best_val_acc * 100:.2f}%")
    print(f"Saved best model to:  {best_model_path}")
    print(f"Saved epoch log to:   {log_path}")
    print(f"Saved curves plot to: {curves_path}")


if __name__ == "__main__":
    main()
