"""
Standalone evaluation script for the trained 11-class modulation classifier.

Evaluates the existing checkpoint (backend/models/best_model.pt) on the complete
RadioML 2016.10A test split using the exact deterministic split and preprocessing
pipeline from the final 50-epoch training run.

Does NOT modify best_model.pt, train.py, main.py, or any existing configurations.
"""

import sys
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server/script execution
import matplotlib.pyplot as plt

# Ensure backend root is in sys.path
backend_dir = Path(__file__).resolve().parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from config.label_config import MODULATION_CLASSES, NUM_CLASSES, LABEL_TO_IDX, IDX_TO_LABEL
from config.preprocessing_config import TARGET_LENGTH
from data.radioml_loader import RadioMLLoader
from data.preprocessor import SignalPreprocessor
from models.cnn_classifier import ModulationCNN


def set_seed(seed: int = 42):
    """Set global seeds for exact reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def plot_and_save_confusion_matrix(
    cm: np.ndarray,
    classes: list,
    save_path: Path,
    title: str = "11-Class Modulation Classifier - Confusion Matrix"
):
    """
    Plot and save confusion matrix with publication-quality formatting.
    ROWS = actual classes
    COLUMNS = predicted classes
    """
    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    
    # Plot matrix using Blues colormap
    cax = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title, fontsize=14, fontweight='bold', pad=18)
    fig.colorbar(cax, fraction=0.046, pad=0.04)

    # Tick marks and labels
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(classes, rotation=45, ha='right', fontsize=10, fontweight='medium')
    ax.set_yticklabels(classes, fontsize=10, fontweight='medium')

    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold', labelpad=10)
    ax.set_ylabel('Actual Label', fontsize=12, fontweight='bold', labelpad=10)

    # Determine threshold for text color contrast
    thresh = cm.max() / 2.0

    # Annotate each cell with raw count and row-percentage
    for i in range(cm.shape[0]):
        row_total = cm[i].sum()
        for j in range(cm.shape[1]):
            count = cm[i, j]
            pct = (count / row_total * 100.0) if row_total > 0 else 0.0
            
            # Show count and percentage for readability
            text_color = "white" if count > thresh else "black"
            ax.text(
                j, i, f"{count}\n({pct:.1f}%)",
                ha="center", va="center",
                color=text_color,
                fontsize=7.5,
                fontweight='normal'
            )

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"[INFO] Confusion matrix plot saved to: {save_path}")


def evaluate():
    """Main evaluation pipeline."""
    # 0. Set seed for complete determinism
    seed = 42
    set_seed(seed)
    
    print("=" * 70)
    print(" 11-CLASS MODULATION CLASSIFIER - COMPREHENSIVE EVALUATION")
    print("=" * 70)
    
    # 1. Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Compute device: {device}")
    
    # 2. Check and load model checkpoint
    model_path = backend_dir / 'models' / 'best_model.pt'
    if not model_path.exists():
        raise FileNotFoundError(f"[ERROR] Checkpoint not found at: {model_path}")
    
    print(f"[INFO] Loading model checkpoint from: {model_path}")
    model = ModulationCNN(num_classes=NUM_CLASSES)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()  # Strictly evaluation mode (disables dropout, fixes batchnorm)
    print(f"[INFO] Loaded ModulationCNN with {NUM_CLASSES} classes successfully.")

    # 3. Load RadioML dataset
    print("\n[INFO] Loading RadioML 2016.10A dataset...")
    loader = RadioMLLoader(classes=MODULATION_CLASSES)
    if not loader.load_dataset():
        raise RuntimeError("[ERROR] Failed to load RadioML dataset from backend/data/radioml/RML2016.10a_dict.pkl")

    # 4. Recreate exact test split used in training
    print(f"[INFO] Recreating seeded train/val/test split (seed={seed}, ratios: 0.70 / 0.15 / 0.15)...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = loader.get_train_val_test_split(
        classes=MODULATION_CLASSES,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        random_seed=seed
    )
    print(f"[INFO] Split sizes — Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # 5. Preprocess signals using the exact original pipeline
    print(f"[INFO] Preprocessing test signals (target_length={TARGET_LENGTH})...")
    preprocessor = SignalPreprocessor(target_length=TARGET_LENGTH)
    
    X_proc = []
    y_exp = []
    for sig, label in zip(X_test, y_test):
        windows = preprocessor.preprocess_iq(sig)
        X_proc.append(windows)
        y_exp.extend([label] * len(windows))
    
    X_test_proc = np.vstack(X_proc)
    y_test_exp = np.array(y_exp)
    
    print(f"[INFO] Preprocessed test tensor shape: {X_test_proc.shape}, labels count: {len(y_test_exp)}")

    # 6. Build test DataLoader
    test_dataset = TensorDataset(
        torch.from_numpy(X_test_proc).float(),
        torch.from_numpy(y_test_exp).long()
    )
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # 7. Run inference on complete test set
    print("\n[INFO] Running inference on complete test set...")
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_y.numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # 8. Compute Metrics
    overall_accuracy = float(np.mean(all_preds == all_labels))
    
    # Confusion matrix: ROWS = actual, COLUMNS = predicted
    cm = confusion_matrix(all_labels, all_preds, labels=range(NUM_CLASSES))
    
    # Classification report dict
    report_dict = classification_report(
        all_labels,
        all_preds,
        labels=range(NUM_CLASSES),
        target_names=MODULATION_CLASSES,
        output_dict=True,
        zero_division=0
    )

    # Calculate per-class accuracy (recall of each class = correctly predicted / total true)
    per_class_metrics = {}
    for idx, cls_name in enumerate(MODULATION_CLASSES):
        cls_total = np.sum(all_labels == idx)
        cls_correct = cm[idx, idx]
        cls_acc = float(cls_correct / cls_total) if cls_total > 0 else 0.0
        
        per_class_metrics[cls_name] = {
            "class_index": idx,
            "precision": float(report_dict[cls_name]["precision"]),
            "recall": float(report_dict[cls_name]["recall"]),
            "f1-score": float(report_dict[cls_name]["f1-score"]),
            "support": int(report_dict[cls_name]["support"]),
            "per_class_accuracy": cls_acc,
            "correct_count": int(cls_correct)
        }

    # 9. Print Formatted Classification Report
    print("\n" + "=" * 58)
    print("Classification Report")
    print("=" * 58)
    print(f"{'Class':<12} {'Precision':>10} {'Recall':>10} {'F1-score':>10} {'Support':>10}")
    print("-" * 58)
    for cls_name in MODULATION_CLASSES:
        metrics = per_class_metrics[cls_name]
        print(f"{cls_name:<12} {metrics['precision']:>10.4f} {metrics['recall']:>10.4f} {metrics['f1-score']:>10.4f} {metrics['support']:>10d}")
    print("-" * 58)
    print(f"{'accuracy':<12} {'':>10} {'':>10} {overall_accuracy:>10.4f} {len(all_labels):>10d}")
    print(f"{'macro avg':<12} {report_dict['macro avg']['precision']:>10.4f} {report_dict['macro avg']['recall']:>10.4f} {report_dict['macro avg']['f1-score']:>10.4f} {int(report_dict['macro avg']['support']):>10d}")
    print(f"{'weighted avg':<12} {report_dict['weighted avg']['precision']:>10.4f} {report_dict['weighted avg']['recall']:>10.4f} {report_dict['weighted avg']['f1-score']:>10.4f} {int(report_dict['weighted avg']['support']):>10d}")
    print("=" * 58)

    # 10. Accuracy comparison with reported baseline (56.14%)
    baseline_acc = 0.5613939393939394  # 56.14%
    print(f"\nOverall Test Accuracy:       {overall_accuracy * 100:.2f}% ({overall_accuracy:.6f})")
    print(f"Previously Reported Accuracy: {baseline_acc * 100:.2f}% ({baseline_acc:.6f})")
    
    diff = abs(overall_accuracy - baseline_acc)
    if diff < 1e-4:
        print(f"[SUCCESS] Evaluated test accuracy matches previously reported 56.14% exactly! (Diff: {diff:.6e})")
    else:
        print(f"[WARNING] Evaluated accuracy differs from 56.14% by {diff * 100:.4f}%.")
        print("[INVESTIGATION] Checking potential discrepancies in test split, random seed, or preprocessing.")

    # 11. Save confusion matrix image
    cm_image_path = backend_dir / 'confusion_matrix.png'
    plot_and_save_confusion_matrix(cm, MODULATION_CLASSES, cm_image_path)

    # 12. Save numerical results JSON
    json_path = backend_dir / 'classification_report.json'
    results_payload = {
        "overall_accuracy": overall_accuracy,
        "previously_reported_accuracy": baseline_acc,
        "accuracy_matches_baseline": bool(diff < 1e-4),
        "total_test_samples": int(len(all_labels)),
        "class_order": MODULATION_CLASSES,
        "per_class_metrics": per_class_metrics,
        "macro_avg": {
            "precision": float(report_dict["macro avg"]["precision"]),
            "recall": float(report_dict["macro avg"]["recall"]),
            "f1-score": float(report_dict["macro avg"]["f1-score"]),
            "support": int(report_dict["macro avg"]["support"])
        },
        "weighted_avg": {
            "precision": float(report_dict["weighted avg"]["precision"]),
            "recall": float(report_dict["weighted avg"]["recall"]),
            "f1-score": float(report_dict["weighted avg"]["f1-score"]),
            "support": int(report_dict["weighted avg"]["support"])
        },
        "confusion_matrix": {
            "description": "ROWS = actual classes, COLUMNS = predicted classes",
            "class_order": MODULATION_CLASSES,
            "matrix": cm.tolist()
        }
    }

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results_payload, f, indent=2)
    print(f"[INFO] Classification report JSON saved to: {json_path}")
    print("\n[INFO] Evaluation completed successfully.")
    return results_payload


if __name__ == '__main__':
    evaluate()
