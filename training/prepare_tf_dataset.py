"""
PlantIQ AI Brain - TensorFlow Dataset Preparation
Processes PlantVillage raw images into train/val splits for TF training.
Filters to 12 crop types (36 disease classes), excluding healthy-only crops.

Usage: python training/prepare_tf_dataset.py
"""
import os
import sys
import json
import shutil
import random
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

# ─── Configuration ───────────────────────────────────────────────────────
SOURCE_DIR = Path(__file__).parent.parent / "data" / "plantvillage_extracted" / "raw" / "color"
DEST_DIR = Path(__file__).parent.parent / "data" / "tf_disease_dataset"

# Crops to EXCLUDE (only have "healthy" class — useless for disease detection)
EXCLUDE_CROPS = {"Blueberry", "Soybean"}

VAL_SPLIT = 0.20
RANDOM_SEED = 42


def get_crop_name(folder_name: str) -> str:
    """Extract crop name from folder like 'Apple___Apple_scab'."""
    parts = folder_name.split("___")
    return parts[0] if parts else folder_name


def get_crop_base(crop_name: str) -> str:
    """Get the base crop name for filtering (e.g., 'Cherry' from 'Cherry_(including_sour)')."""
    return crop_name.split("_")[0].split("(")[0].split(",")[0]


def clean_class_name(folder_name: str) -> str:
    """Create a clean, filesystem-safe class name."""
    clean = folder_name.replace(",", "").replace("(", "").replace(")", "")
    clean = clean.replace("  ", " ").replace(" ", "_")
    # Collapse triple+ underscores to triple (keep the ___ delimiter)
    while "____" in clean:
        clean = clean.replace("____", "___")
    return clean.strip("_")


def prepare_dataset():
    """Main dataset preparation pipeline."""
    print("=" * 70)
    print("  PlantIQ AI Brain - TensorFlow Dataset Preparation")
    print("=" * 70)

    if not SOURCE_DIR.exists():
        print(f"\n[ERROR] Source directory not found: {SOURCE_DIR}")
        print("Please ensure PlantVillage dataset is extracted at:")
        print(f"  {SOURCE_DIR}")
        sys.exit(1)

    # ─── 1. Discover all classes ───────────────────────────────────────
    all_folders = sorted([d for d in SOURCE_DIR.iterdir() if d.is_dir()])
    print(f"\n[*] Found {len(all_folders)} total categories in PlantVillage")

    # ─── 2. Filter to target crops ─────────────────────────────────────
    selected_folders = []
    excluded_count = 0
    crop_stats = defaultdict(list)

    for folder in all_folders:
        crop = get_crop_name(folder.name)
        crop_base = get_crop_base(crop)

        if crop_base in EXCLUDE_CROPS:
            excluded_count += 1
            print(f"   [SKIP] {folder.name} ('{crop_base}' excluded — healthy-only crop)")
            continue

        selected_folders.append(folder)
        crop_stats[crop].append(folder.name)

    print(f"\n[*] Selected {len(selected_folders)} classes from {len(crop_stats)} crop types")
    print(f"[*] Excluded {excluded_count} classes (healthy-only crops)")

    # ─── 3. Print crop summary ─────────────────────────────────────────
    print(f"\n  {'Crop':<35} {'Classes':<8} {'Diseases'}")
    print("  " + "-" * 75)
    for crop, classes in sorted(crop_stats.items()):
        diseases = [c.split("___")[1][:35] if "___" in c else "?" for c in classes]
        print(f"  {crop:<35} {len(classes):<8} {', '.join(diseases)}")

    # ─── 4. Clean destination ──────────────────────────────────────────
    if DEST_DIR.exists():
        print(f"\n[*] Cleaning existing dataset directory: {DEST_DIR}")
        shutil.rmtree(DEST_DIR)

    train_dir = DEST_DIR / "train"
    val_dir = DEST_DIR / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    # ─── 5. Split and copy images ──────────────────────────────────────
    print(f"\n[*] Splitting images (train: {1 - VAL_SPLIT:.0%}, val: {VAL_SPLIT:.0%})...\n")

    random.seed(RANDOM_SEED)
    class_mapping = {}
    total_train = 0
    total_val = 0
    class_index = 0
    per_class_stats = []

    for folder in selected_folders:
        class_name = clean_class_name(folder.name)

        # Get all image files
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".JPG", ".JPEG", ".PNG"}
        images = sorted([
            f for f in folder.iterdir()
            if f.suffix in valid_exts and f.is_file()
        ])

        if len(images) == 0:
            print(f"   [WARN] No images found in {folder.name}, skipping")
            continue

        # Shuffle deterministically
        random.shuffle(images)

        # Split
        split_idx = int(len(images) * (1 - VAL_SPLIT))
        train_images = images[:split_idx]
        val_images = images[split_idx:]

        # Create class directories
        train_class_dir = train_dir / class_name
        val_class_dir = val_dir / class_name
        train_class_dir.mkdir(parents=True, exist_ok=True)
        val_class_dir.mkdir(parents=True, exist_ok=True)

        # Copy files
        for img in train_images:
            shutil.copy2(img, train_class_dir / img.name)
        for img in val_images:
            shutil.copy2(img, val_class_dir / img.name)

        # Record mapping
        disease_name = folder.name.split("___")[1] if "___" in folder.name else "unknown"
        class_mapping[str(class_index)] = {
            "class_name": class_name,
            "original_folder": folder.name,
            "crop": get_crop_name(folder.name),
            "disease": disease_name,
        }

        per_class_stats.append({
            "index": class_index,
            "class": class_name,
            "total": len(images),
            "train": len(train_images),
            "val": len(val_images),
        })

        total_train += len(train_images)
        total_val += len(val_images)
        class_index += 1

        print(
            f"   [{class_index:2d}/{len(selected_folders)}] {class_name:<55} "
            f"train={len(train_images):>5}  val={len(val_images):>4}  total={len(images):>5}"
        )

    # ─── 6. Save class mapping ─────────────────────────────────────────
    mapping_path = DEST_DIR / "class_mapping.json"
    with open(mapping_path, "w") as f:
        json.dump(class_mapping, f, indent=2)

    # ─── 7. Save stats ─────────────────────────────────────────────────
    stats = {
        "total_images": total_train + total_val,
        "train_images": total_train,
        "val_images": total_val,
        "num_classes": class_index,
        "num_crops": len(crop_stats),
        "val_split": VAL_SPLIT,
        "random_seed": RANDOM_SEED,
        "crops": list(sorted(crop_stats.keys())),
        "per_class": per_class_stats,
    }
    stats_path = DEST_DIR / "dataset_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    # ─── 8. Print summary ──────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print(f"  DATASET PREPARATION COMPLETE")
    print(f"{'=' * 70}")
    print(f"  Total images:      {total_train + total_val:,}")
    print(f"  Training images:   {total_train:,}")
    print(f"  Validation images: {total_val:,}")
    print(f"  Classes:           {class_index}")
    print(f"  Crop types:        {len(crop_stats)}")
    print(f"  Output directory:  {DEST_DIR}")
    print(f"  Class mapping:     {mapping_path}")
    print(f"  Dataset stats:     {stats_path}")
    print(f"{'=' * 70}")

    # ─── 9. Class imbalance report ─────────────────────────────────────
    if per_class_stats:
        min_class = min(per_class_stats, key=lambda x: x["total"])
        max_class = max(per_class_stats, key=lambda x: x["total"])
        imbalance_ratio = max_class["total"] / max(min_class["total"], 1)

        print(f"\n  Class Imbalance Report:")
        print(f"    Smallest class: {min_class['class']} ({min_class['total']} images)")
        print(f"    Largest class:  {max_class['class']} ({max_class['total']} images)")
        print(f"    Imbalance ratio: {imbalance_ratio:.1f}x")

        if imbalance_ratio > 5:
            print(f"    [WARN] High imbalance! Class weights will be computed during training.")

    return stats


if __name__ == "__main__":
    prepare_dataset()
