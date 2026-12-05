"""Download the EuroSAT (RGB) dataset and save basic exploration outputs."""

import csv
from collections import Counter
from pathlib import Path
import random

import matplotlib.pyplot as plt
from torchvision.datasets import EuroSAT

from seed import set_seed

# Reproducibility seed and project paths
SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def save_sample_grid(dataset: EuroSAT, output_path: Path, num_samples: int = 20) -> None:
    """Save a 4x5 grid of randomly sampled EuroSAT images with their class names."""
    indices = random.sample(range(len(dataset)), num_samples)

    fig, axes = plt.subplots(4, 5, figsize=(14, 11))
    fig.suptitle("EuroSAT (RGB) — 20 Sample Satellite Images", fontsize=14, fontweight="bold")

    for ax, idx in zip(axes.flat, indices):
        image, label_idx = dataset[idx]
        class_name = dataset.classes[label_idx]
        ax.imshow(image)
        ax.set_title(class_name, fontsize=10)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_class_counts(dataset: EuroSAT, csv_path: Path, md_path: Path) -> None:
    """Compute class counts from the dataset and save them as CSV and Markdown tables."""
    counts = Counter(dataset.targets)
    total = len(dataset)

    rows = []
    for class_idx, class_name in enumerate(dataset.classes):
        count = counts[class_idx]
        pct = (count / total) * 100.0
        rows.append((class_idx, class_name, count, pct))

    # Save CSV table
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "count", "percentage"])
        for class_idx, class_name, count, pct in rows:
            writer.writerow([class_idx, class_name, count, f"{pct:.2f}%"])
        writer.writerow(["-", "Total", total, "100.00%"])

    # Save Markdown table for easy reading on GitHub
    lines = [
        "# EuroSAT (RGB) Class Counts",
        "",
        "| Class ID | Class Name | Count | Percentage |",
        "|---:|---|---:|---:|",
    ]
    for class_idx, class_name, count, pct in rows:
        lines.append(f"| {class_idx} | {class_name} | {count} | {pct:.2f}% |")
    lines.append(f"| - | **Total** | **{total}** | **100.00%** |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Print table to terminal
    print("\nClass counts:")
    print(f"{'ID':>2}  {'Class Name':<22}  {'Count':>6}  {'Pct':>7}")
    print("-" * 44)
    for class_idx, class_name, count, pct in rows:
        print(f"{class_idx:>2}  {class_name:<22}  {count:>6}  {pct:>6.2f}%")
    print("-" * 44)
    print(f"{'':>2}  {'Total':<22}  {total:>6}  {100.00:>6.2f}%")


def main() -> None:
    """Load EuroSAT into data/ and save sample images and class count tables into results/."""
    set_seed(SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading EuroSAT dataset into: {DATA_DIR}")
    dataset = EuroSAT(root=str(DATA_DIR), download=True)
    print(f"Loaded {len(dataset)} images across {len(dataset.classes)} classes.")

    sample_img_path = RESULTS_DIR / "sample_images.png"
    save_sample_grid(dataset, sample_img_path, num_samples=20)
    print(f"Saved sample image grid to: {sample_img_path}")

    csv_path = RESULTS_DIR / "class_counts.csv"
    md_path = RESULTS_DIR / "class_counts.md"
    save_class_counts(dataset, csv_path, md_path)
    print(f"Saved class counts table to: {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
