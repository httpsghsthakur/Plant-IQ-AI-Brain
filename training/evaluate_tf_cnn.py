"""
PlantIQ AI Brain - TensorFlow CNN Evaluation
Comprehensive model evaluation with classification report, confusion matrix,
per-crop accuracy analysis, and visualization.

Usage: python training/evaluate_tf_cnn.py
"""
import os
import sys
import csv
import json
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow import keras


def evaluate(
    model_dir: str = None,
    data_dir: str = None,
    image_size: int = 224,
    batch_size: int = 32,
):
    """Run comprehensive evaluation on the trained TF model."""
    print("=" * 70)
    print("  PlantIQ AI Brain - CNN Evaluation Report")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # ─── Load Model ───────────────────────────────────────────────────
    if model_dir is None:
        model_dir = config.MODELS_DIR / "disease_vision_tf"
    else:
        model_dir = Path(model_dir)

    model_path = model_dir / "best_model.keras"
    if not model_path.exists():
        model_path = model_dir / "final_model.keras"

    if not model_path.exists():
        print(f"[ERROR] No model found at {model_dir}")
        sys.exit(1)

    print(f"\n[*] Loading model from: {model_path}")
    model = keras.models.load_model(str(model_path))
    print(f"[*] Model loaded successfully ({model_path.stat().st_size / 1e6:.1f} MB)")

    # ─── Load Class Mapping ───────────────────────────────────────────
    mapping_path = model_dir / "class_mapping.json"
    if mapping_path.exists():
        with open(mapping_path) as f:
            class_mapping = json.load(f)
        class_names = []
        for i in range(len(class_mapping)):
            item = class_mapping[str(i)]
            if isinstance(item, dict):
                class_names.append(item.get("class_name", f"class_{i}"))
            else:
                class_names.append(str(item))
    else:
        class_names = None

    # ─── Load Validation Data ─────────────────────────────────────────
    if data_dir is None:
        data_dir = str(Path(__file__).parent.parent / "data" / "tf_disease_dataset")

    val_dir = Path(data_dir) / "val"

    if not val_dir.exists():
        print(f"[ERROR] Validation directory not found: {val_dir}")
        sys.exit(1)

    val_ds = keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode="int",
        shuffle=False,
    )

    if class_names is None:
        class_names = val_ds.class_names

    num_classes = len(class_names)
    print(f"[*] Evaluating {num_classes} classes\n")

    # ─── Run Predictions ──────────────────────────────────────────────
    print("[*] Running predictions on validation set...")

    all_labels = []
    all_preds = []
    all_probs = []

    for images, labels in val_ds:
        probs = model.predict(images, verbose=0)
        preds = np.argmax(probs, axis=1)
        all_labels.extend(labels.numpy())
        all_preds.extend(preds)
        all_probs.extend(probs)

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    # ─── Overall Accuracy ─────────────────────────────────────────────
    overall_accuracy = np.mean(all_labels == all_preds)
    print(f"\n{'=' * 70}")
    print(f"  OVERALL VALIDATION ACCURACY: {overall_accuracy * 100:.2f}%")
    print(f"{'=' * 70}")

    # ─── Top-5 Accuracy ───────────────────────────────────────────────
    top5_correct = 0
    for i, label in enumerate(all_labels):
        top5_indices = np.argsort(all_probs[i])[-5:]
        if label in top5_indices:
            top5_correct += 1
    top5_accuracy = top5_correct / len(all_labels)
    print(f"  Top-5 Accuracy: {top5_accuracy * 100:.2f}%")

    # ─── Per-Class Metrics ────────────────────────────────────────────
    print(f"\n{'=' * 74}")
    print(f"  Per-Class Classification Report")
    print(f"{'=' * 74}")
    print(f"\n  {'Class':<50} {'Prec':>6} {'Rec':>6} {'F1':>6} {'Sup':>6}")
    print("  " + "-" * 72)

    per_class_metrics = []

    for i in range(num_classes):
        tp = int(np.sum((all_preds == i) & (all_labels == i)))
        fp = int(np.sum((all_preds == i) & (all_labels != i)))
        fn = int(np.sum((all_preds != i) & (all_labels == i)))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        support = int(np.sum(all_labels == i))

        class_display = class_names[i][:48]
        print(f"  {class_display:<50} {precision:>6.3f} {recall:>6.3f} {f1:>6.3f} {support:>6}")

        per_class_metrics.append({
            "class_index": i,
            "class_name": class_names[i],
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1_score": round(float(f1), 4),
            "support": support,
        })

    # Macro averages
    macro_precision = np.mean([m["precision"] for m in per_class_metrics])
    macro_recall = np.mean([m["recall"] for m in per_class_metrics])
    macro_f1 = np.mean([m["f1_score"] for m in per_class_metrics])
    print("  " + "-" * 72)
    print(f"  {'MACRO AVERAGE':<50} {macro_precision:>6.3f} {macro_recall:>6.3f} {macro_f1:>6.3f} {len(all_labels):>6}")

    # ─── Per-Crop Accuracy ────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"  Per-Crop Aggregated Accuracy")
    print(f"{'=' * 60}")

    crop_results = defaultdict(lambda: {"correct": 0, "total": 0, "classes": []})

    for i, name in enumerate(class_names):
        parts = name.split("___")
        crop = parts[0] if len(parts) > 1 else name.split("_")[0]

        mask = all_labels == i
        correct = int(np.sum(all_preds[mask] == all_labels[mask]))
        total = int(np.sum(mask))

        crop_results[crop]["correct"] += correct
        crop_results[crop]["total"] += total
        crop_results[crop]["classes"].append(name)

    print(f"\n  {'Crop':<30} {'Accuracy':>10} {'Images':>8} {'Classes':>8}")
    print("  " + "-" * 58)

    crop_accuracies = {}
    for crop, data in sorted(crop_results.items()):
        acc = data["correct"] / data["total"] if data["total"] > 0 else 0
        crop_accuracies[crop] = round(float(acc), 4)
        status = "OK" if acc >= 0.92 else "!!"
        print(f"  [{status}] {crop:<27} {acc * 100:>8.2f}% {data['total']:>8} {len(data['classes']):>8}")

    # ─── Top Confused Pairs ───────────────────────────────────────────
    print(f"\n{'=' * 80}")
    print(f"  Top 20 Most Confused Class Pairs")
    print(f"{'=' * 80}")

    confusion_pairs = defaultdict(int)
    for true_label, pred_label in zip(all_labels, all_preds):
        if true_label != pred_label:
            pair = (class_names[int(true_label)], class_names[int(pred_label)])
            confusion_pairs[pair] += 1

    sorted_pairs = sorted(confusion_pairs.items(), key=lambda x: x[1], reverse=True)[:20]

    print(f"\n  {'True Class':<35} {'Predicted As':<35} {'Count':>6}")
    print("  " + "-" * 78)
    for (true_cls, pred_cls), count in sorted_pairs:
        print(f"  {true_cls[:33]:<35} {pred_cls[:33]:<35} {count:>6}")

    # ─── Save Evaluation Report ───────────────────────────────────────
    report = {
        "timestamp": datetime.now().isoformat(),
        "model_path": str(model_path),
        "model_size_mb": round(model_path.stat().st_size / 1e6, 2),
        "overall_accuracy": round(float(overall_accuracy), 4),
        "top5_accuracy": round(float(top5_accuracy), 4),
        "macro_precision": round(float(macro_precision), 4),
        "macro_recall": round(float(macro_recall), 4),
        "macro_f1": round(float(macro_f1), 4),
        "num_classes": num_classes,
        "total_val_images": len(all_labels),
        "target_met": bool(overall_accuracy >= 0.92),
        "per_class_metrics": per_class_metrics,
        "per_crop_accuracy": crop_accuracies,
        "top_confused_pairs": [
            {"true": t, "predicted": p, "count": c}
            for (t, p), c in sorted_pairs
        ],
    }

    report_path = model_dir / "evaluation_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[*] Evaluation report saved: {report_path}")

    # ─── Save Confusion Matrix as CSV ─────────────────────────────────
    confusion_matrix = np.zeros((num_classes, num_classes), dtype=int)
    for true_label, pred_label in zip(all_labels, all_preds):
        confusion_matrix[int(true_label)][int(pred_label)] += 1

    cm_path = model_dir / "confusion_matrix.csv"
    with open(cm_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([""] + class_names)
        for i, row in enumerate(confusion_matrix):
            writer.writerow([class_names[i]] + list(row))
    print(f"[*] Confusion matrix saved: {cm_path}")

    # ─── Generate Plots ───────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns

        # 1. Confusion Matrix Heatmap
        fig, ax = plt.subplots(figsize=(22, 20))
        sns.heatmap(
            confusion_matrix, annot=False, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names, ax=ax,
        )
        ax.set_title(
            f"PlantIQ Disease Detection — Confusion Matrix\n"
            f"Overall Accuracy: {overall_accuracy * 100:.2f}%",
            fontsize=14, fontweight="bold",
        )
        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("True", fontsize=12)
        plt.xticks(rotation=90, fontsize=5)
        plt.yticks(rotation=0, fontsize=5)
        plt.tight_layout()

        cm_plot_path = model_dir / "confusion_matrix.png"
        plt.savefig(str(cm_plot_path), dpi=150)
        plt.close()
        print(f"[*] Confusion matrix plot saved: {cm_plot_path}")

        # 2. Per-Crop Accuracy Bar Chart
        fig, ax = plt.subplots(figsize=(12, 6))
        crops = list(crop_accuracies.keys())
        accs = [crop_accuracies[c] * 100 for c in crops]
        colors = ["#2ecc71" if a >= 92 else "#e74c3c" for a in accs]
        bars = ax.barh(crops, accs, color=colors, edgecolor="white", linewidth=0.5)
        ax.axvline(x=92, color="red", linestyle="--", linewidth=1.5, label="92% Target")
        ax.set_xlabel("Accuracy (%)", fontsize=11)
        ax.set_title("Per-Crop Disease Detection Accuracy", fontweight="bold", fontsize=13)
        ax.legend(fontsize=10)
        for bar, acc in zip(bars, accs):
            ax.text(
                bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{acc:.1f}%", va="center", fontsize=9,
            )
        plt.tight_layout()

        crop_plot_path = model_dir / "per_crop_accuracy.png"
        plt.savefig(str(crop_plot_path), dpi=150)
        plt.close()
        print(f"[*] Per-crop accuracy plot saved: {crop_plot_path}")

        # 3. Training Curves (if history exists)
        history_path = model_dir / "training_history.json"
        if history_path.exists():
            with open(history_path) as f:
                history = json.load(f)

            fig, axes = plt.subplots(1, 2, figsize=(14, 5))

            # Accuracy
            offset = 0
            for phase_name, phase_data in history.items():
                epochs_range = range(offset, offset + len(phase_data.get("accuracy", [])))
                if "accuracy" in phase_data:
                    axes[0].plot(epochs_range, phase_data["accuracy"], label=f"{phase_name} train")
                if "val_accuracy" in phase_data:
                    axes[0].plot(epochs_range, phase_data["val_accuracy"], label=f"{phase_name} val", linestyle="--")
                offset += len(phase_data.get("accuracy", []))

            axes[0].set_title("Accuracy", fontweight="bold")
            axes[0].set_xlabel("Epoch")
            axes[0].set_ylabel("Accuracy")
            axes[0].legend(fontsize=8)
            axes[0].grid(True, alpha=0.3)
            axes[0].axhline(y=0.92, color="red", linestyle=":", alpha=0.5, label="92% target")

            # Loss
            offset = 0
            for phase_name, phase_data in history.items():
                epochs_range = range(offset, offset + len(phase_data.get("loss", [])))
                if "loss" in phase_data:
                    axes[1].plot(epochs_range, phase_data["loss"], label=f"{phase_name} train")
                if "val_loss" in phase_data:
                    axes[1].plot(epochs_range, phase_data["val_loss"], label=f"{phase_name} val", linestyle="--")
                offset += len(phase_data.get("loss", []))

            axes[1].set_title("Loss", fontweight="bold")
            axes[1].set_xlabel("Epoch")
            axes[1].set_ylabel("Loss")
            axes[1].legend(fontsize=8)
            axes[1].grid(True, alpha=0.3)

            fig.suptitle("PlantIQ CNN Training Curves", fontsize=14, fontweight="bold")
            plt.tight_layout()

            curves_path = model_dir / "training_curves.png"
            plt.savefig(str(curves_path), dpi=150)
            plt.close()
            print(f"[*] Training curves plot saved: {curves_path}")

    except ImportError:
        print("[WARN] matplotlib/seaborn not available. Skipping plot generation.")

    # ─── Final Summary ────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print(f"  EVALUATION SUMMARY")
    print(f"{'=' * 70}")
    print(f"  Overall Accuracy:   {overall_accuracy * 100:.2f}%")
    print(f"  Top-5 Accuracy:     {top5_accuracy * 100:.2f}%")
    print(f"  Macro F1-Score:     {macro_f1:.4f}")
    print(f"  Total Val Images:   {len(all_labels):,}")
    print(f"  Model Size:         {model_path.stat().st_size / 1e6:.1f} MB")
    print(f"  Target (92%):       {'MET' if overall_accuracy >= 0.92 else 'NOT MET'}")
    print(f"{'=' * 70}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PlantIQ CNN Evaluator")
    parser.add_argument("--model_dir", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    evaluate(
        model_dir=args.model_dir,
        data_dir=args.data_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
    )
