"""
4-Class Modulation Classification Training & Transfer Learning Script
====================================================================

Key Features:
  1. Targets 4 specific modulation classes:
       0: BPSK
       1: QPSK
       2: 8PSK
       3: 16QAM (mapped from RadioML 'QAM16')
  2. Filters RadioML 2016.10A to only these 4 classes across all SNRs.
  3. Stratified 70% / 15% / 15% train/val/test split across (class, SNR) combinations
     with ZERO data leakage (raw samples partitioned before windowing).
  4. Preserves identical preprocessing pipeline (SignalPreprocessor, target_length=128).
  5. Architecture-safe transfer learning from either V1 (best_model.pt) or
     V2 (best_model_v2.pt) with automatic or explicit architecture validation.
  6. Command-line configurable starting checkpoint and hyperparameters.
  7. Safeguards against overwriting V1/V2 checkpoints or metrics.
  8. Saves exclusively to:
       Model   : backend/models/best_model_4class.pt
       Metrics : backend/metrics_4class.json
  9. Comprehensive evaluation: per-class precision, recall, F1-score, support,
     overall accuracy, 4x4 confusion matrix, and ROC/AUC curves.

Usage Examples (DO NOT RUN WHILE V2 TRAINING IS IN PROGRESS):
  # Train from scratch using V2 architecture:
  python backend/train_4class.py --epochs 30

  # Transfer learning from V1 baseline checkpoint:
  python backend/train_4class.py --checkpoint backend/models/best_model.pt --lr 0.0005

  # Transfer learning from V2 checkpoint:
  python backend/train_4class.py --checkpoint backend/models/best_model_v2.pt --lr 0.0005

  # Transfer learning with frozen backbone (train only 4-class classification head):
  python backend/train_4class.py --checkpoint backend/models/best_model_v2.pt --freeze-backbone
"""

import sys
import os
import random
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Ensure backend root is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc as sk_auc
from sklearn.preprocessing import label_binarize

from config.label_config_4class import (
    MODULATION_CLASSES_4CLASS,
    NUM_CLASSES_4CLASS,
    LABEL_TO_IDX_4CLASS,
    IDX_TO_LABEL_4CLASS,
    RADIOML_KEY_MAP,
    to_radioml_key
)
from config.preprocessing_config import TARGET_LENGTH, WINDOW_OVERLAP
from data.preprocessor import SignalPreprocessor
from data.radioml_loader import RadioMLLoader
from models.cnn_classifier_4class import (
    ModulationCNN_V1,
    ModulationCNN_V2,
    build_4class_model,
    detect_checkpoint_architecture,
    load_checkpoint_for_transfer
)


# ═══════════════════════════════════════════════════════════════════════════════
#  PATH CONFIGURATION & SAFETY CHECKS
# ═══════════════════════════════════════════════════════════════════════════════

MODELS_DIR = BACKEND_DIR / "models"
TARGET_MODEL_PATH = MODELS_DIR / "best_model_4class.pt"
TARGET_METRICS_PATH = BACKEND_DIR / "metrics_4class.json"

# Protected baseline paths — NEVER OVERWRITE
PROTECTED_PATHS = [
    MODELS_DIR / "best_model.pt",
    MODELS_DIR / "best_model_30epoch_backup.pt",
    MODELS_DIR / "best_model_v2.pt",
    MODELS_DIR / "last_model_v2.pt",
    BACKEND_DIR / "metrics.json",
    BACKEND_DIR / "metrics_30epoch_backup.json",
    BACKEND_DIR / "metrics_v2.json"
]


def assert_safe_target_paths(model_path: Path, metrics_path: Path):
    """Enforce that training will never overwrite any V1 or V2 files."""
    norm_m = model_path.resolve()
    norm_met = metrics_path.resolve()
    for protected in PROTECTED_PATHS:
        if protected.exists():
            resolved = protected.resolve()
            if norm_m == resolved or norm_met == resolved:
                raise RuntimeError(
                    f"[SAFETY VIOLATION] Target path conflicts with protected baseline: {resolved}"
                )


def set_seed(seed: int = 42):
    """Set global random seed for exact reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[SEED] Reproducibility seed set to {seed}")


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA LOADING & STRATIFIED SPLIT (4 CLASSES ONLY)
# ═══════════════════════════════════════════════════════════════════════════════

def load_and_preprocess_4class_dataset(
    dataset_path: Optional[Path] = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Dict[str, Any]]:
    """
    Load RadioML 2016.10A, filter strictly to the 4 classes:
    (BPSK, QPSK, 8PSK, 16QAM), perform stratified splitting, and preprocess windows.
    
    Returns:
        (X_train, y_train), (X_val, y_val), (X_test, y_test), data_stats
    """
    print("\n" + "═" * 70)
    print("  LOADING 4-CLASS DATASET (RadioML 2016.10A)")
    print("═" * 70)

    # Use existing RadioMLLoader to load the raw pickle
    loader = RadioMLLoader(classes=MODULATION_CLASSES_4CLASS)
    if dataset_path:
        loader.dataset_dir = Path(dataset_path).parent
        loader.DATASET_FILE = Path(dataset_path).name

    if not loader.load_dataset():
        raise FileNotFoundError(
            f"Could not load RadioML dataset from {loader.dataset_dir / loader.DATASET_FILE}. "
            "Please ensure RML2016.10a_dict.pkl exists in backend/data/radioml/"
        )

    print(f"[DATA] Available dataset SNRs: {loader.snrs}")
    print(f"[DATA] Target 4 Classes: {MODULATION_CLASSES_4CLASS}")
    for cls in MODULATION_CLASSES_4CLASS:
        print(f"  - '{cls}' (RadioML dictionary key: '{to_radioml_key(cls)}') -> class index {LABEL_TO_IDX_4CLASS[cls]}")

    # Extract signals only for the 4 classes
    X_raw_list: List[np.ndarray] = []
    y_raw_list: List[int] = []
    snr_raw_list: List[int] = []
    stratify_keys: List[str] = []

    per_class_counts: Dict[str, int] = {cls: 0 for cls in MODULATION_CLASSES_4CLASS}

    for cls in MODULATION_CLASSES_4CLASS:
        cls_idx = LABEL_TO_IDX_4CLASS[cls]
        rml_key = to_radioml_key(cls)

        for snr in loader.snrs:
            key = (rml_key, snr)
            if key not in loader.data:
                continue

            signals = loader.data[key]
            for sig in signals:
                # sig shape in RadioML is (2, N) -> transpose to (N, 2)
                X_raw_list.append(sig.T)
                y_raw_list.append(cls_idx)
                snr_raw_list.append(snr)
                # Composite stratification key guarantees balanced (class, SNR) distribution
                stratify_keys.append(f"{cls_idx}_{snr}")
                per_class_counts[cls] += 1

    total_samples = len(X_raw_list)
    print(f"[DATA] Extracted {total_samples:,d} raw signals across 4 classes:")
    for cls, count in per_class_counts.items():
        print(f"  - {cls:<8}: {count:,d} samples ({count/total_samples*100:.1f}%)")

    X_raw = np.array(X_raw_list, dtype=np.float32)
    y_raw = np.array(y_raw_list, dtype=np.int64)
    stratify_arr = np.array(stratify_keys)

    # ── Stratified Split without Data Leakage ──────────────────────────────────
    # Split raw signals before windowing/preprocessing
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Ratios must sum to 1.0"
    val_test_ratio = val_ratio + test_ratio
    test_share_of_val_test = test_ratio / val_test_ratio

    print(f"[DATA] Performing stratified split (Train {train_ratio*100:.0f}%, Val {val_ratio*100:.0f}%, Test {test_ratio*100:.0f}%)...")
    idx_all = np.arange(total_samples)

    # First split: Train vs (Val + Test)
    idx_train, idx_temp, y_train_raw, y_temp_raw = train_test_split(
        idx_all,
        y_raw,
        test_size=val_test_ratio,
        stratify=stratify_arr,
        random_state=seed
    )

    stratify_temp = stratify_arr[idx_temp]

    # Second split: Val vs Test
    idx_val, idx_test, _, _ = train_test_split(
        idx_temp,
        y_temp_raw,
        test_size=test_share_of_val_test,
        stratify=stratify_temp,
        random_state=seed
    )

    X_train_raw = X_raw[idx_train]
    y_train_raw = y_raw[idx_train]
    X_val_raw   = X_raw[idx_val]
    y_val_raw   = y_raw[idx_val]
    X_test_raw  = X_raw[idx_test]
    y_test_raw  = y_raw[idx_test]

    print(f"[DATA] Raw Split counts — Train: {len(X_train_raw):,d}, Val: {len(X_val_raw):,d}, Test: {len(X_test_raw):,d}")

    # ── Preprocessing (Preserve standard SignalPreprocessor) ───────────────────
    print(f"[DATA] Applying SignalPreprocessor (target_length={TARGET_LENGTH}, overlap={WINDOW_OVERLAP})...")
    preprocessor = SignalPreprocessor(target_length=TARGET_LENGTH)

    def preprocess_split(X_split, y_split):
        X_out, y_out = [], []
        for sig, lbl in zip(X_split, y_split):
            windows = preprocessor.preprocess_iq(sig)
            X_out.append(windows)
            y_out.extend([lbl] * len(windows))
        return np.vstack(X_out), np.array(y_out, dtype=np.int64)

    X_train, y_train = preprocess_split(X_train_raw, y_train_raw)
    X_val,   y_val   = preprocess_split(X_val_raw,   y_val_raw)
    X_test,  y_test  = preprocess_split(X_test_raw,  y_test_raw)

    print(f"[DATA] Final windowed dataset shapes:")
    print(f"  Train: X={X_train.shape}, y={y_train.shape}")
    print(f"  Val  : X={X_val.shape}, y={y_val.shape}")
    print(f"  Test : X={X_test.shape}, y={y_test.shape}")

    data_stats = {
        'total_raw_samples': total_samples,
        'per_class_counts': per_class_counts,
        'train_samples': len(X_train),
        'val_samples': len(X_val),
        'test_samples': len(X_test),
        'classes': MODULATION_CLASSES_4CLASS,
        'label_to_idx': LABEL_TO_IDX_4CLASS
    }

    return (X_train, y_train), (X_val, y_val), (X_test, y_test), data_stats


# ═══════════════════════════════════════════════════════════════════════════════
#  TRAINING & EVALUATION LOOPS
# ═══════════════════════════════════════════════════════════════════════════════

def train_epoch(model: nn.Module, loader: DataLoader, optimizer: optim.Optimizer, criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        correct += (preds == batch_y).sum().item()
        total += batch_y.size(0)

    return total_loss / len(loader), correct / total


def evaluate_split(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            logits = model(batch_x)
            loss = criterion(logits, batch_y)

            total_loss += loss.item()
            preds = logits.argmax(dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)

    return total_loss / len(loader), correct / total


def evaluate_test_set(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device
) -> Dict[str, Any]:
    """Compute complete evaluation metrics: Accuracy, Precision, Recall, F1, Confusion Matrix, ROC."""
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            logits = model(batch_x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(batch_y.numpy())
            all_probs.extend(probs)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    overall_accuracy = float(np.mean(all_preds == all_labels))
    cm = confusion_matrix(all_labels, all_preds, labels=range(NUM_CLASSES_4CLASS))
    report = classification_report(
        all_labels,
        all_preds,
        target_names=MODULATION_CLASSES_4CLASS,
        output_dict=True
    )

    # ROC curves for 4 classes
    y_bin = label_binarize(all_labels, classes=range(NUM_CLASSES_4CLASS))
    roc_data = []
    for i in range(NUM_CLASSES_4CLASS):
        fpr, tpr, _ = roc_curve(y_bin[:, i], all_probs[:, i])
        roc_data.append({
            'class_idx': i,
            'class_name': MODULATION_CLASSES_4CLASS[i],
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'auc': float(sk_auc(fpr, tpr))
        })

    return {
        'test_accuracy': overall_accuracy,
        'confusion_matrix': cm.tolist(),
        'classification_report': report,
        'roc_curves': roc_data,
        'class_names': MODULATION_CLASSES_4CLASS,
        'label_to_idx': LABEL_TO_IDX_4CLASS,
        'idx_to_label': {str(k): v for k, v in IDX_TO_LABEL_4CLASS.items()}
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN TRAINING ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════════

def run_training_4class(
    checkpoint: Optional[str] = None,
    source: str = "auto",
    arch: str = "v2",
    freeze_backbone: bool = False,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    weight_decay: float = 1e-4,
    seed: int = 42,
    save_model_path: Path = TARGET_MODEL_PATH,
    save_metrics_path: Path = TARGET_METRICS_PATH
):
    """
    Main training workflow for 4-class modulation classifier.
    """
    # 1. Enforce safety checks
    save_model_path = Path(save_model_path)
    save_metrics_path = Path(save_metrics_path)
    assert_safe_target_paths(save_model_path, save_metrics_path)
    save_model_path.parent.mkdir(parents=True, exist_ok=True)

    # 2. Reproducibility
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] Training on: {device}")

    # 3. Model initialization / Transfer Learning
    transfer_meta = None
    if checkpoint:
        # Resolve convenience shortcuts like "v1" or "v2"
        ckpt_path = checkpoint
        if ckpt_path.lower() == 'v1':
            ckpt_path = str(MODELS_DIR / "best_model.pt")
        elif ckpt_path.lower() == 'v2':
            ckpt_path = str(MODELS_DIR / "best_model_v2.pt")

        print(f"\n[TRANSFER] Initializing transfer learning from checkpoint: {ckpt_path}")
        model, transfer_meta = load_checkpoint_for_transfer(
            checkpoint_path=Path(ckpt_path),
            expected_arch=source if source != "auto" else None,
            num_classes=NUM_CLASSES_4CLASS,
            freeze_backbone=freeze_backbone,
            device=device
        )
        print(f"[TRANSFER] Verified architecture: {transfer_meta['architecture'].upper()}")
        print(f"[TRANSFER] Transferred {transfer_meta['transferred_keys_count']} backbone parameter tensors.")
        print(f"[TRANSFER] Re-initialized 4-class classification head.")
        if freeze_backbone:
            print(f"[TRANSFER] Backbone is FROZEN ({transfer_meta['frozen_params_count']} parameters frozen).")
        else:
            print(f"[TRANSFER] Full fine-tuning enabled across all layers.")
    else:
        print(f"\n[MODEL] Initializing {arch.upper()} 4-Class Model from scratch...")
        model = build_4class_model(arch=arch, num_classes=NUM_CLASSES_4CLASS).to(device)

    print(f"[MODEL] Trainable parameters: {model.count_parameters():,d}")

    # 4. Load & Split Data (Filtered to 4 classes)
    (X_train, y_train), (X_val, y_val), (X_test, y_test), data_stats = load_and_preprocess_4class_dataset(
        seed=seed
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).long()),
        batch_size=batch_size,
        shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val).float(), torch.from_numpy(y_val).long()),
        batch_size=batch_size,
        shuffle=False
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test).float(), torch.from_numpy(y_test).long()),
        batch_size=batch_size,
        shuffle=False
    )

    # 5. Loss, Optimizer, Scheduler
    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=4, min_lr=1e-6
    )

    # 6. Training Loop
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'lr': []}
    best_val_acc = 0.0
    best_epoch = 0

    print(f"\n[TRAIN] Beginning training for {epochs} epochs...")
    print(f"  {'Epoch':>5} │ {'Tr-Loss':>8} │ {'Tr-Acc':>8} │ {'Va-Loss':>8} │ {'Va-Acc':>8} │ {'LR':>10} │ {'Note'}")
    print(f"  {'─'*5}─┼─{'─'*8}─┼─{'─'*8}─┼─{'─'*8}─┼─{'─'*8}─┼─{'─'*10}─┼─{'─'*12}")

    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]['lr']
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        va_loss, va_acc = evaluate_split(model, val_loader, criterion, device)

        history['train_loss'].append(float(tr_loss))
        history['train_acc'].append(float(tr_acc))
        history['val_loss'].append(float(va_loss))
        history['val_acc'].append(float(va_acc))
        history['lr'].append(float(current_lr))

        scheduler.step(va_acc)

        note = ""
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_epoch = epoch
            torch.save(model.state_dict(), save_model_path)
            note = "★ best"

        print(f"  {epoch:>5} │ {tr_loss:>8.4f} │ {tr_acc:>8.4f} │ {va_loss:>8.4f} │ {va_acc:>8.4f} │ {current_lr:>10.2e} │ {note}")

    print(f"\n[TRAIN] Completed. Best validation accuracy: {best_val_acc*100:.2f}% at epoch {best_epoch}")
    print(f"[CHECKPOINT] Best model saved to: {save_model_path}")

    # 7. Test Set Evaluation
    print(f"\n[EVAL] Loading best checkpoint from {save_model_path} for final test evaluation...")
    model.load_state_dict(torch.load(save_model_path, map_location=device))
    eval_results = evaluate_test_set(model, test_loader, device)

    # 8. Print Formatted Evaluation Report
    print("\n" + "═" * 70)
    print("  4-CLASS MODEL EVALUATION RESULTS (TEST SET)")
    print("═" * 70)
    print(f"  Overall Accuracy : {eval_results['test_accuracy']*100:.2f}%")
    print("\n  Per-Class Metrics:")
    print(f"  {'Class':<10} {'Precision':>12} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
    print(f"  {'─'*10}─┼─{'─'*12}─┼─{'─'*10}─┼─{'─'*10}─┼─{'─'*10}")
    rep = eval_results['classification_report']
    for cls in MODULATION_CLASSES_4CLASS:
        m = rep.get(cls, {})
        print(f"  {cls:<10} │ {m.get('precision', 0):>12.4f} │ {m.get('recall', 0):>10.4f} │ {m.get('f1-score', 0):>10.4f} │ {int(m.get('support', 0)):>10,d}")

    print("\n  Confusion Matrix (Rows: True, Cols: Predicted):")
    print(f"  {'':<10} " + " ".join([f"{c:>8}" for c in MODULATION_CLASSES_4CLASS]))
    cm = eval_results['confusion_matrix']
    for idx, row in enumerate(cm):
        row_str = " ".join([f"{val:>8d}" for val in row])
        print(f"  {MODULATION_CLASSES_4CLASS[idx]:<10} {row_str}")

    # 9. Save Metrics
    metrics_payload = {
        'model_version': '4class',
        'architecture': getattr(model, 'arch_version', arch),
        'transfer_learning': transfer_meta,
        'dataset_statistics': data_stats,
        'history': history,
        'best_epoch': best_epoch,
        'best_val_accuracy': best_val_acc,
        'evaluation': eval_results
    }

    with open(save_metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\n[SAVE] Metrics saved successfully to: {save_metrics_path}")
    print("═" * 70)
    return model, metrics_payload


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI PARSER (Does NOT train automatically upon import)
# ═══════════════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train 4-Class Modulation Classifier (BPSK, QPSK, 8PSK, 16QAM) with Transfer Learning"
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help="Path to starting checkpoint (or shortcut 'v1' / 'v2') for transfer learning"
    )
    parser.add_argument(
        '--source',
        type=str,
        choices=['auto', 'v1', 'v2'],
        default='auto',
        help="Expected architecture of starting checkpoint (default: auto-detect)"
    )
    parser.add_argument(
        '--arch',
        type=str,
        choices=['v1', 'v2'],
        default='v2',
        help="Architecture if training from scratch (default: v2)"
    )
    parser.add_argument(
        '--freeze-backbone',
        action='store_true',
        help="Freeze transferred feature extractor and train only the 4-class head"
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=30,
        help="Number of training epochs (default: 30)"
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help="Batch size for training and evaluation (default: 32)"
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=0.001,
        help="Learning rate (default: 0.001, recommend 0.0005 for transfer learning)"
    )
    parser.add_argument(
        '--weight-decay',
        type=float,
        default=1e-4,
        help="Weight decay (L2 penalty) for AdamW (default: 1e-4)"
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help="Random seed for data split and training reproducibility (default: 42)"
    )
    parser.add_argument(
        '--save-model',
        type=str,
        default=str(TARGET_MODEL_PATH),
        help=f"Destination path for best model (default: {TARGET_MODEL_PATH})"
    )
    parser.add_argument(
        '--save-metrics',
        type=str,
        default=str(TARGET_METRICS_PATH),
        help=f"Destination path for metrics JSON (default: {TARGET_METRICS_PATH})"
    )
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    run_training_4class(
        checkpoint=args.checkpoint,
        source=args.source,
        arch=args.arch,
        freeze_backbone=args.freeze_backbone,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        save_model_path=Path(args.save_model),
        save_metrics_path=Path(args.save_metrics)
    )
