"""Create a reproducible 70/15/15 stratified train/val/test split for EuroSAT."""

from collections import Counter
import json
from pathlib import Path

from sklearn.model_selection import train_test_split
from torchvision.datasets import EuroSAT

from seed import set_seed

# Reproducibility seed and project paths
SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def count_classes(targets: list[int], indices: list[int], num_classes: int) -> list[int]:
    """Return a list with the image count for each class ID in the given indices."""
    counts = Counter([targets[i] for i in indices])
    return [counts[c] for c in range(num_classes)]


def format_split_table(
    classes: list[str],
    train_counts: list[int],
    val_counts: list[int],
    test_counts: list[int],
) -> tuple[str, str]:
    """Format class counts per split for both terminal printing and Markdown saving."""
    # Terminal table
    term_lines = [
        f"{'ID':>2}  {'Class Name':<22}  {'Train':>6}  {'Val':>6}  {'Test':>6}  {'Total':>6}",
        "-" * 60,
    ]
    md_lines = [
        "# EuroSAT (RGB) Stratified Split Summary (70 / 15 / 15)",
        "",
        "| Class ID | Class Name | Train (70%) | Val (15%) | Test (15%) | Total |",
        "|---:|---|---:|---:|---:|---:|",
    ]

    for idx, name in enumerate(classes):
        tr, va, te = train_counts[idx], val_counts[idx], test_counts[idx]
        tot = tr + va + te
        term_lines.append(f"{idx:>2}  {name:<22}  {tr:>6}  {va:>6}  {te:>6}  {tot:>6}")
        md_lines.append(f"| {idx} | {name} | {tr} | {va} | {te} | {tot} |")

    tr_sum, va_sum, te_sum = sum(train_counts), sum(val_counts), sum(test_counts)
    grand_total = tr_sum + va_sum + te_sum
    term_lines.append("-" * 60)
    term_lines.append(
        f"{'':>2}  {'Total':<22}  {tr_sum:>6}  {va_sum:>6}  {te_sum:>6}  {grand_total:>6}"
    )
    md_lines.append(f"| - | **Total** | **{tr_sum}** | **{va_sum}** | **{te_sum}** | **{grand_total}** |")

    return "\n".join(term_lines), "\n".join(md_lines) + "\n"


def main() -> None:
    """Create stratified 70/15/15 split indices and save JSON + Markdown summary."""
    set_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    dataset = EuroSAT(root=str(DATA_DIR), download=False)
    targets = list(dataset.targets)
    all_indices = list(range(len(dataset)))

    train_idx, temp_idx = train_test_split(
        all_indices, test_size=0.3, stratify=targets, random_state=SEED
    )

    temp_targets = [targets[i] for i in temp_idx]

    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, stratify=temp_targets, random_state=SEED
    )

    # Save exact split indices so every later step reuses the same split
    split_payload = {
        "seed": SEED,
        "ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "classes": dataset.classes,
        "train": train_idx,
        "val": val_idx,
        "test": test_idx,
    }
    split_json_path = RESULTS_DIR / "split_indices.json"
    with split_json_path.open("w", encoding="utf-8") as f:
        json.dump(split_payload, f, indent=2)
    print(f"Saved split indices to: {split_json_path}")

    # Compute and save per-class counts across the three splits
    num_classes = len(dataset.classes)
    train_counts = count_classes(targets, train_idx, num_classes)
    val_counts = count_classes(targets, val_idx, num_classes)
    test_counts = count_classes(targets, test_idx, num_classes)

    term_table, md_table = format_split_table(
        dataset.classes, train_counts, val_counts, test_counts
    )
    summary_path = RESULTS_DIR / "split_summary.md"
    summary_path.write_text(md_table, encoding="utf-8")

    print("\n" + term_table)
    print(f"\nSaved split summary table to: {summary_path}")


if __name__ == "__main__":
    main()
