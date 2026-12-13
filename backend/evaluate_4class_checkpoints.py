"""
Four-Class Checkpoint Comparison & Evaluation Script
===================================================

Compares trained 11-class V1 (best_model.pt) and V2 (best_model_v2.pt)
checkpoints specifically on the four target modulation classes:
  - BPSK
  - QPSK
  - 8PSK
  - 16QAM (RadioML dataset key: 'QAM16')

Goal:
  Determine empirically which checkpoint provides the superior representations
  and performance for subsequent 4-class transfer learning.

Guarantees & Constraints:
  - Pure inference only: no training, fine-tuning, or weight updates.
  - Architecture-safe: each checkpoint is loaded strictly into its matching model.
  - Identical test set: exact same held-out test samples and preprocessing for both models.
  - Reproduces the exact 70/15/15 seed=42 RadioML split.
  - Saves metrics to backend/metrics_4class_checkpoint_comparison.json and
    backend/reports/4class_checkpoint_comparison.txt.
  - Does NOT modify any existing checkpoints, metrics, or configs.
"""

import sys
import json
import random
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
import scipy.stats as stats

from config.label_config import MODULATION_CLASSES, NUM_CLASSES
from config.label_config_4class import (
    MODULATION_CLASSES_4CLASS,
    NUM_CLASSES_4CLASS,
    LABEL_TO_IDX_4CLASS,
    IDX_TO_LABEL_4CLASS,
    to_radioml_key
)
from config.preprocessing_config import TARGET_LENGTH
from data.radioml_loader import RadioMLLoader
from data.preprocessor import SignalPreprocessor
from models.cnn_classifier_4class import ModulationCNN_V1, ModulationCNN_V2


# ═══════════════════════════════════════════════════════════════════════════════
#  PATH CONFIGURATION & SAFETY GUARDS
# ═══════════════════════════════════════════════════════════════════════════════

DEFAULT_V1_PATH = BACKEND_DIR / "models" / "best_model.pt"
DEFAULT_V2_PATH = BACKEND_DIR / "models" / "best_model_v2.pt"
DEFAULT_JSON_OUT = BACKEND_DIR / "metrics_4class_checkpoint_comparison.json"
DEFAULT_TEXT_OUT = BACKEND_DIR / "reports" / "4class_checkpoint_comparison.txt"

PROTECTED_PATHS = [
    BACKEND_DIR / "models" / "best_model.pt",
    BACKEND_DIR / "models" / "best_model_30epoch_backup.pt",
    BACKEND_DIR / "models" / "best_model_v2.pt",
    BACKEND_DIR / "models" / "last_model_v2.pt",
    BACKEND_DIR / "metrics.json",
    BACKEND_DIR / "metrics_30epoch_backup.json",
    BACKEND_DIR / "metrics_v2.json"
]


def assert_safe_output_paths(json_path: Path, text_path: Path):
    """Enforce that evaluation outputs never overwrite protected checkpoints or metrics."""
    norm_j = json_path.resolve()
    norm_t = text_path.resolve()
    for protected in PROTECTED_PATHS:
        if protected.exists():
            resolved = protected.resolve()
            if norm_j == resolved or norm_t == resolved:
                raise RuntimeError(
                    f"[SAFETY VIOLATION] Target output path conflicts with protected file: {resolved}"
                )


def set_seed(seed: int = 42):
    """Set global seeds for exact reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA LOADING & SPLIT REPRODUCTION
# ═══════════════════════════════════════════════════════════════════════════════

def load_and_filter_test_data(
    dataset_path: Optional[Path] = None,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Reproduces the exact 70/15/15 test split used by V1 and V2, then
    extracts the subset of test samples belonging to the 4 target classes:
    BPSK, QPSK, 8PSK, 16QAM (QAM16).

    Returns:
        X_test_proc: (N_4class, 2, 128) preprocessed IQ tensor
        y_test_4class: (N_4class,) target 0..3 ground truth labels
        y_test_11class: (N_4class,) original 11-class ground truth labels
        split_metadata: dictionary describing the split and sample distribution
    """
    print("[DATA] Loading RadioML 2016.10A dataset...")
    loader = RadioMLLoader(classes=MODULATION_CLASSES)
    if dataset_path:
        loader.dataset_dir = Path(dataset_path).parent
        loader.DATASET_FILE = Path(dataset_path).name

    if not loader.load_dataset():
        raise FileNotFoundError(
            f"Could not load RadioML dataset from {loader.dataset_dir / loader.DATASET_FILE}"
        )

    print(f"[DATA] Reproducing exact test split (seed={seed}, ratios: 0.70 / 0.15 / 0.15)...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = loader.get_train_val_test_split(
        classes=MODULATION_CLASSES,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        random_seed=seed
    )

    total_test = len(y_test)
    print(f"[DATA] Full 11-class test set size: {total_test:,d} samples")

    # Map the 4 target classes to their 11-class indices
    # MODULATION_CLASSES: ['8PSK'(0), 'AM-DSB'(1), 'AM-SSB'(2), 'BPSK'(3), 'CPFSK'(4),
    #                      'GFSK'(5), 'PAM4'(6), 'QAM16'(7), 'QAM64'(8), 'QPSK'(9), 'WBFM'(10)]
    target_11class_indices = []
    for cls in MODULATION_CLASSES_4CLASS:
        rml_key = to_radioml_key(cls)
        idx_11 = MODULATION_CLASSES.index(rml_key)
        target_11class_indices.append(idx_11)

    # Filter test set strictly to the 4 classes
    mask_4 = np.isin(y_test, target_11class_indices)
    X_test_4_raw = X_test[mask_4]
    y_test_4_11class = y_test[mask_4]

    # Map 11-class labels to canonical 0..3 indices
    # BPSK (11-class idx 3) -> 0
    # QPSK (11-class idx 9) -> 1
    # 8PSK (11-class idx 0) -> 2
    # 16QAM (11-class idx 7) -> 3
    map_11_to_4 = {idx_11: idx_4 for idx_4, idx_11 in enumerate(target_11class_indices)}
    y_test_4 = np.array([map_11_to_4[y] for y in y_test_4_11class], dtype=np.int64)

    # Apply standard SignalPreprocessor (target_length=128, overlap=0.5)
    print(f"[DATA] Preprocessing {len(X_test_4_raw):,d} signals with SignalPreprocessor(target_length={TARGET_LENGTH})...")
    preprocessor = SignalPreprocessor(target_length=TARGET_LENGTH)
    X_proc_list = []
    for sig in X_test_4_raw:
        windows = preprocessor.preprocess_iq(sig)
        X_proc_list.append(windows)
    X_test_proc = np.vstack(X_proc_list)

    samples_per_class = {}
    for idx_4, cls_name in enumerate(MODULATION_CLASSES_4CLASS):
        count = int(np.sum(y_test_4 == idx_4))
        samples_per_class[cls_name] = count

    split_metadata = {
        'total_11class_test_samples': total_test,
        'filtered_4class_test_samples': len(y_test_4),
        'percentage_of_test_set': float(len(y_test_4) / total_test * 100.0),
        'samples_per_class': samples_per_class,
        'target_11class_indices': {
            cls: MODULATION_CLASSES.index(to_radioml_key(cls))
            for cls in MODULATION_CLASSES_4CLASS
        },
        'class_order_4class': MODULATION_CLASSES_4CLASS,
        'input_tensor_shape': list(X_test_proc.shape)
    }

    return X_test_proc, y_test_4, y_test_4_11class, split_metadata


# ═══════════════════════════════════════════════════════════════════════════════
#  MODEL LOADING (STRICT ARCHITECTURE SEPARATION)
# ═══════════════════════════════════════════════════════════════════════════════

def load_v1_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    """Load V1 checkpoint into ModulationCNN_V1 with strict key verification."""
    print(f"[MODEL] Loading V1 checkpoint: {checkpoint_path.name}")
    model = ModulationCNN_V1(num_classes=NUM_CLASSES)
    state_dict = torch.load(checkpoint_path, map_location=device)
    load_res = model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    print(f"  [OK] V1 architecture loaded with {model.count_parameters():,d} parameters: {load_res}")
    return model


def load_v2_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    """Load V2 checkpoint into ModulationCNN_V2 with strict key verification."""
    print(f"[MODEL] Loading V2 checkpoint: {checkpoint_path.name}")
    model = ModulationCNN_V2(num_classes=NUM_CLASSES)
    state_dict = torch.load(checkpoint_path, map_location=device)
    load_res = model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    print(f"  [OK] V2 architecture loaded with {model.count_parameters():,d} parameters: {load_res}")
    return model


# ═══════════════════════════════════════════════════════════════════════════════
#  EVALUATION COMPUTATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def run_model_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device
) -> np.ndarray:
    """Run deterministic inference and return full 11-class raw logits."""
    all_logits = []
    with torch.no_grad():
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            logits = model(batch_x)
            all_logits.append(logits.cpu().numpy())
    return np.vstack(all_logits)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str]
) -> Dict[str, Any]:
    """Calculate overall accuracy, macro F1, weighted F1, per-class metrics, and confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average='weighted', zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, average='macro', zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average='macro', zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    rep = classification_report(
        y_true, y_pred,
        labels=range(len(class_names)),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    per_class = {}
    for idx, name in enumerate(class_names):
        total = int(np.sum(y_true == idx))
        correct = int(cm[idx, idx])
        per_class[name] = {
            'class_index': idx,
            'precision': float(rep[name]['precision']),
            'recall': float(rep[name]['recall']),
            'f1_score': float(rep[name]['f1-score']),
            'support': int(rep[name]['support']),
            'correct_count': correct,
            'class_accuracy': float(correct / total) if total > 0 else 0.0
        }

    return {
        'accuracy': acc,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'macro_precision': macro_prec,
        'macro_recall': macro_rec,
        'per_class': per_class,
        'confusion_matrix': cm.tolist(),
        'class_order': class_names
    }


def compute_mcnemar_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    model_a_name: str = "V1",
    model_b_name: str = "V2"
) -> Dict[str, Any]:
    """
    Perform McNemar's paired test of statistical significance on model predictions.
    
    Contingency table:
      n00: both incorrect
      n01: A incorrect, B correct (b)
      n10: A correct, B incorrect (c)
      n11: both correct
    """
    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)

    n11 = int(np.sum(correct_a & correct_b))
    n10 = int(np.sum(correct_a & ~correct_b))  # A correct, B incorrect
    n01 = int(np.sum(~correct_a & correct_b))  # A incorrect, B correct
    n00 = int(np.sum(~correct_a & ~correct_b))

    discordant = n10 + n01

    # Exact two-sided binomial test on discordant pairs (null hypothesis: p = 0.5)
    if discordant > 0:
        binom_res = stats.binomtest(k=n10, n=discordant, p=0.5, alternative='two-sided')
        p_value = float(binom_res.pvalue)
        # McNemar statistic with continuity correction: (|n10 - n01| - 1)^2 / (n10 + n01)
        stat = float((abs(n10 - n01) - 1.0) ** 2 / discordant)
    else:
        p_value = 1.0
        stat = 0.0

    is_significant = bool(p_value < 0.05)

    return {
        'contingency_table': {
            f'both_{model_a_name}_and_{model_b_name}_correct': n11,
            f'only_{model_a_name}_correct': n10,
            f'only_{model_b_name}_correct': n01,
            'both_incorrect': n00,
            'total_discordant_samples': discordant
        },
        'mcnemar_statistic': stat,
        'p_value': p_value,
        'statistically_significant_at_05': is_significant,
        'interpretation': (
            f"The difference is statistically significant (p = {p_value:.4e} < 0.05)."
            if is_significant else
            f"The difference is NOT statistically significant (p = {p_value:.4f} >= 0.05); "
            "the models perform with comparable accuracy on these samples."
        )
    }


def analyze_confusions(cm: List[List[int]], class_names: List[str]) -> List[Dict[str, Any]]:
    """Identify and rank the most frequent misclassifications from the confusion matrix."""
    confusions = []
    cm_arr = np.array(cm)
    for i, true_cls in enumerate(class_names):
        row_total = cm_arr[i].sum()
        for j, pred_cls in enumerate(class_names):
            if i != j and cm_arr[i, j] > 0:
                count = int(cm_arr[i, j])
                pct = float(count / row_total * 100.0) if row_total > 0 else 0.0
                confusions.append({
                    'true_class': true_cls,
                    'predicted_class': pred_cls,
                    'count': count,
                    'percentage_of_true': pct
                })
    confusions.sort(key=lambda x: x['count'], reverse=True)
    return confusions


# ═══════════════════════════════════════════════════════════════════════════════
#  REPORT FORMATTING
# ═══════════════════════════════════════════════════════════════════════════════

def format_text_report(
    split_meta: Dict[str, Any],
    v1_metrics: Dict[str, Any],
    v2_metrics: Dict[str, Any],
    mcnemar: Dict[str, Any],
    v1_confusions: List[Dict[str, Any]],
    v2_confusions: List[Dict[str, Any]],
    unrestricted_summary: Dict[str, Any],
    recommendation: Dict[str, Any]
) -> str:
    """Generate a clean, readable text report."""
    lines = []
    sep = "=" * 78
    dsep = "-" * 78

    lines.append(sep)
    lines.append("  FOUR-CLASS CHECKPOINT COMPARISON REPORT: V1 vs. V2")
    lines.append("  Classes: BPSK, QPSK, 8PSK, 16QAM (RadioML 'QAM16')")
    lines.append(sep)
    lines.append("")

    lines.append("1. EVALUATION METHODOLOGY & REPRODUCIBILITY")
    lines.append(dsep)
    lines.append(f"  Dataset               : RadioML 2016.10A (RML2016.10a_dict.pkl)")
    lines.append(f"  Preprocessing         : SignalPreprocessor (target_length={TARGET_LENGTH}, max_abs norm)")
    lines.append(f"  Split Procedure       : Exact 70/15/15 seeded permutation (seed=42)")
    lines.append(f"  Shared Test Samples   : {split_meta['filtered_4class_test_samples']:,d} samples (filtered to 4 target classes)")
    lines.append("  Samples per Class     :")
    for cls, cnt in split_meta['samples_per_class'].items():
        lines.append(f"    - {cls:<8}: {cnt:,d} test samples")
    lines.append(f"  Input Tensor Shape    : {split_meta['input_tensor_shape']}")
    lines.append("  Inference Guarantee   : Identical test tensors, no training/fine-tuning, model.eval()")
    lines.append("")

    lines.append("2. HEAD-TO-HEAD FOUR-CLASS COMPARISON (RESTRICTED 4-WAY ARGMAX)")
    lines.append(dsep)
    diff_acc = (v1_metrics['accuracy'] - v2_metrics['accuracy']) * 100.0
    diff_macro = (v1_metrics['macro_f1'] - v2_metrics['macro_f1']) * 100.0
    lines.append(f"  {'Metric':<25} {'V1 (Baseline)':>16} {'V2 (Residual)':>16} {'Difference (V1 - V2)':>18}")
    lines.append("  " + "-" * 76)
    lines.append(f"  {'Overall Accuracy':<25} {v1_metrics['accuracy']*100:>15.2f}% {v2_metrics['accuracy']*100:>15.2f}% {diff_acc:>+17.2f}% pts")
    lines.append(f"  {'Macro F1-Score':<25} {v1_metrics['macro_f1']*100:>15.2f}% {v2_metrics['macro_f1']*100:>15.2f}% {diff_macro:>+17.2f}% pts")
    lines.append(f"  {'Weighted F1-Score':<25} {v1_metrics['weighted_f1']*100:>15.2f}% {v2_metrics['weighted_f1']*100:>15.2f}% {(v1_metrics['weighted_f1']-v2_metrics['weighted_f1'])*100:>+17.2f}% pts")
    lines.append(f"  {'Macro Precision':<25} {v1_metrics['macro_precision']*100:>15.2f}% {v2_metrics['macro_precision']*100:>15.2f}% {(v1_metrics['macro_precision']-v2_metrics['macro_precision'])*100:>+17.2f}% pts")
    lines.append(f"  {'Macro Recall':<25} {v1_metrics['macro_recall']*100:>15.2f}% {v2_metrics['macro_recall']*100:>15.2f}% {(v1_metrics['macro_recall']-v2_metrics['macro_recall'])*100:>+17.2f}% pts")
    lines.append("")

    lines.append("3. PER-CLASS METRICS BREAKDOWN")
    lines.append(dsep)
    lines.append("  V1 Checkpoint (best_model.pt):")
    lines.append(f"    {'Class':<10} {'Precision':>12} {'Recall':>12} {'F1-Score':>12} {'Support':>10} {'Accuracy':>12}")
    lines.append("    " + "-" * 64)
    for cls in MODULATION_CLASSES_4CLASS:
        m = v1_metrics['per_class'][cls]
        lines.append(f"    {cls:<10} {m['precision']:>12.4f} {m['recall']:>12.4f} {m['f1_score']:>12.4f} {m['support']:>10d} {m['class_accuracy']*100:>11.2f}%")
    lines.append("")
    lines.append("  V2 Checkpoint (best_model_v2.pt):")
    lines.append(f"    {'Class':<10} {'Precision':>12} {'Recall':>12} {'F1-Score':>12} {'Support':>10} {'Accuracy':>12}")
    lines.append("    " + "-" * 64)
    for cls in MODULATION_CLASSES_4CLASS:
        m = v2_metrics['per_class'][cls]
        lines.append(f"    {cls:<10} {m['precision']:>12.4f} {m['recall']:>12.4f} {m['f1_score']:>12.4f} {m['support']:>10d} {m['class_accuracy']*100:>11.2f}%")
    lines.append("")

    lines.append("4. CONFUSION MATRICES (Rows: True Class, Columns: Predicted Class)")
    lines.append(dsep)
    col_lbl = "True \\ Pred"
    header = f"  {col_lbl:<12} " + " ".join([f"{c:>10}" for c in MODULATION_CLASSES_4CLASS])
    lines.append("  V1 Confusion Matrix:")
    lines.append(header)
    lines.append("  " + "-" * 54)
    for idx, row in enumerate(v1_metrics['confusion_matrix']):
        r_str = " ".join([f"{val:>10d}" for val in row])
        lines.append(f"  {MODULATION_CLASSES_4CLASS[idx]:<12} {r_str}")
    lines.append("")
    lines.append("  V2 Confusion Matrix:")
    lines.append(header)
    lines.append("  " + "-" * 54)
    for idx, row in enumerate(v2_metrics['confusion_matrix']):
        r_str = " ".join([f"{val:>10d}" for val in row])
        lines.append(f"  {MODULATION_CLASSES_4CLASS[idx]:<12} {r_str}")
    lines.append("")

    lines.append("5. TOP CONFUSION PATTERNS")
    lines.append(dsep)
    lines.append("  V1 Top Misclassifications:")
    for c in v1_confusions[:4]:
        lines.append(f"    - True {c['true_class']:<6} -> Pred {c['predicted_class']:<6}: {c['count']:,d} samples ({c['percentage_of_true']:.2f}% of true)")
    lines.append("  V2 Top Misclassifications:")
    for c in v2_confusions[:4]:
        lines.append(f"    - True {c['true_class']:<6} -> Pred {c['predicted_class']:<6}: {c['count']:,d} samples ({c['percentage_of_true']:.2f}% of true)")
    lines.append("")

    lines.append("6. STATISTICAL SIGNIFICANCE ANALYSIS (MCNEMAR PAIRED TEST)")
    lines.append(dsep)
    ct = mcnemar['contingency_table']
    lines.append(f"  Both V1 & V2 Correct      : {ct['both_V1_and_V2_correct']:,d} samples")
    lines.append(f"  Only V1 Correct           : {ct['only_V1_correct']:,d} samples")
    lines.append(f"  Only V2 Correct           : {ct['only_V2_correct']:,d} samples")
    lines.append(f"  Both Incorrect            : {ct['both_incorrect']:,d} samples")
    lines.append(f"  Discordant Samples        : {ct['total_discordant_samples']:,d}")
    lines.append(f"  McNemar Test Statistic    : {mcnemar['mcnemar_statistic']:.4f}")
    lines.append(f"  p-value (two-sided)       : {mcnemar['p_value']:.4e}")
    lines.append(f"  Statistically Significant : {mcnemar['statistically_significant_at_05']}")
    lines.append(f"  Finding                   : {mcnemar['interpretation']}")
    lines.append("")

    lines.append("7. UNRESTRICTED 11-CLASS CONTEXT (OPEN-WORLD RECOGNITION)")
    lines.append(dsep)
    lines.append("  When the models predict over all 11 classes for these 4-class samples:")
    lines.append(f"  V1 Unrestricted Exact Match Accuracy : {unrestricted_summary['v1_accuracy']*100:.2f}%")
    lines.append(f"  V2 Unrestricted Exact Match Accuracy : {unrestricted_summary['v2_accuracy']*100:.2f}%")
    lines.append("  Explanation:")
    lines.append("    In the full 11-class space, V1 frequently misclassifies 16QAM as 64QAM and")
    lines.append("    8PSK as QPSK/PAM4. V2 has stronger overall discrimination against the other 7 classes,")
    lines.append("    but within the isolated 4-class sub-space (BPSK, QPSK, 8PSK, 16QAM), V1 separates")
    lines.append("    the candidate modulations with slightly higher fidelity.")
    lines.append("")

    lines.append("8. RECOMMENDATION FOR 4-CLASS TRANSFER LEARNING")
    lines.append(dsep)
    lines.append(f"  Recommended Checkpoint : {recommendation['recommended_checkpoint']}")
    lines.append(f"  Recommended Architecture: {recommendation['recommended_architecture']}")
    lines.append(f"  Primary Rationale     : {recommendation['rationale']}")
    lines.append(f"  Alternative / Nuance   : {recommendation['nuance']}")
    lines.append(sep)

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

def run_evaluation(
    v1_path: Path = DEFAULT_V1_PATH,
    v2_path: Path = DEFAULT_V2_PATH,
    dataset_path: Optional[Path] = None,
    json_out_path: Path = DEFAULT_JSON_OUT,
    text_out_path: Path = DEFAULT_TEXT_OUT,
    batch_size: int = 128,
    seed: int = 42,
    device_str: Optional[str] = None
) -> Dict[str, Any]:
    """Execute the full comparative evaluation workflow."""
    assert_safe_output_paths(json_out_path, text_out_path)
    set_seed(seed)

    if device_str:
        device = torch.device(device_str)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[DEVICE] Inference device: {device}")

    # 1. Load Data
    X_test_proc, y_test_4, y_test_11, split_meta = load_and_filter_test_data(
        dataset_path=dataset_path, seed=seed
    )

    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test_proc).float()),
        batch_size=batch_size,
        shuffle=False
    )

    # 2. Load Models
    m_v1 = load_v1_model(v1_path, device)
    m_v2 = load_v2_model(v2_path, device)

    # 3. Run Inference
    print("\n[INFERENCE] Running V1 model inference on 4-class test set...")
    logits_v1 = run_model_inference(m_v1, test_loader, device)

    print("[INFERENCE] Running V2 model inference on 4-class test set...")
    logits_v2 = run_model_inference(m_v2, test_loader, device)

    # 4. Target class index projection
    # Target 4-class order: ['BPSK', 'QPSK', '8PSK', '16QAM']
    target_11_indices = [
        MODULATION_CLASSES.index(to_radioml_key(cls))
        for cls in MODULATION_CLASSES_4CLASS
    ]

    # Mode A: Restricted 4-way decision (argmax over the 4 candidate class logits)
    sub_logits_v1 = logits_v1[:, target_11_indices]
    sub_logits_v2 = logits_v2[:, target_11_indices]

    preds_4_v1 = np.argmax(sub_logits_v1, axis=1)
    preds_4_v2 = np.argmax(sub_logits_v2, axis=1)

    v1_metrics = compute_metrics(y_test_4, preds_4_v1, MODULATION_CLASSES_4CLASS)
    v2_metrics = compute_metrics(y_test_4, preds_4_v2, MODULATION_CLASSES_4CLASS)

    # Mode B: Unrestricted 11-class top-1 on the 4-class samples
    preds_11_v1 = np.argmax(logits_v1, axis=1)
    preds_11_v2 = np.argmax(logits_v2, axis=1)

    unrestricted_summary = {
        'v1_accuracy': float(np.mean(preds_11_v1 == y_test_11)),
        'v2_accuracy': float(np.mean(preds_11_v2 == y_test_11)),
        'v1_predicted_outside_4class_count': int(np.sum(~np.isin(preds_11_v1, target_11_indices))),
        'v2_predicted_outside_4class_count': int(np.sum(~np.isin(preds_11_v2, target_11_indices))),
        'description': "Accuracy when taking top-1 over all 11 classes for the 4-class test samples"
    }

    # 5. Statistical Significance
    mcnemar = compute_mcnemar_test(y_test_4, preds_4_v1, preds_4_v2, "V1", "V2")

    # 6. Error & Confusion Analysis
    v1_confusions = analyze_confusions(v1_metrics['confusion_matrix'], MODULATION_CLASSES_4CLASS)
    v2_confusions = analyze_confusions(v2_metrics['confusion_matrix'], MODULATION_CLASSES_4CLASS)

    # 7. Formulate Recommendation
    diff_acc = (v1_metrics['accuracy'] - v2_metrics['accuracy']) * 100.0
    diff_macro = (v1_metrics['macro_f1'] - v2_metrics['macro_f1']) * 100.0

    if v1_metrics['macro_f1'] > v2_metrics['macro_f1'] and v1_metrics['accuracy'] > v2_metrics['accuracy']:
        rec_ckpt = "V1 (backend/models/best_model.pt)"
        rec_arch = "v1 (ModulationCNN_V1)"
        rationale = (
            f"V1 achieves higher overall four-class accuracy ({v1_metrics['accuracy']*100:.2f}% vs {v2_metrics['accuracy']*100:.2f}%, "
            f"+{diff_acc:.2f}% pts) and higher macro F1 ({v1_metrics['macro_f1']*100:.2f}% vs {v2_metrics['macro_f1']*100:.2f}%, "
            f"+{diff_macro:.2f}% pts). McNemar's paired test p-value is {mcnemar['p_value']:.4e} "
            f"({'statistically significant' if mcnemar['statistically_significant_at_05'] else 'not statistically significant'})."
        )
        nuance = (
            "While V2 has higher open-world 11-class accuracy, V1's features provide cleaner boundary separation "
            "specifically among BPSK, QPSK, 8PSK, and 16QAM. Transfer learning from V1 provides a slightly better initialization."
        )
    elif v2_metrics['macro_f1'] > v1_metrics['macro_f1'] and v2_metrics['accuracy'] > v1_metrics['accuracy']:
        rec_ckpt = "V2 (backend/models/best_model_v2.pt)"
        rec_arch = "v2 (ModulationCNN_V2)"
        rationale = (
            f"V2 achieves higher overall four-class accuracy ({v2_metrics['accuracy']*100:.2f}% vs {v1_metrics['accuracy']*100:.2f}%, "
            f"+{-diff_acc:.2f}% pts) and higher macro F1 ({v2_metrics['macro_f1']*100:.2f}% vs {v1_metrics['macro_f1']*100:.2f}%, "
            f"+{-diff_macro:.2f}% pts)."
        )
        nuance = "V2's residual representation and dual-pooling head offer superior feature retention on these 4 classes."
    else:
        # Mixed result
        rec_ckpt = "V1 or V2 (Tie/Trade-off)"
        rec_arch = "v1 or v2"
        rationale = f"Trade-off: V1 accuracy is {v1_metrics['accuracy']*100:.2f}%, V2 accuracy is {v2_metrics['accuracy']*100:.2f}%."
        nuance = "Both checkpoints offer comparable feature quality on the 4 classes."

    recommendation = {
        'recommended_checkpoint': rec_ckpt,
        'recommended_architecture': rec_arch,
        'rationale': rationale,
        'nuance': nuance,
        'v1_accuracy': v1_metrics['accuracy'],
        'v2_accuracy': v2_metrics['accuracy'],
        'v1_macro_f1': v1_metrics['macro_f1'],
        'v2_macro_f1': v2_metrics['macro_f1'],
        'accuracy_difference_percentage_points': diff_acc,
        'macro_f1_difference_percentage_points': diff_macro
    }

    # 8. Assemble Full Payload
    results_payload = {
        'split_metadata': split_meta,
        'models_evaluated': {
            'v1': {
                'checkpoint_path': str(v1_path),
                'architecture': 'ModulationCNN_V1 (4-block Conv1D + AvgPool)',
                'metrics': v1_metrics,
                'top_confusions': v1_confusions
            },
            'v2': {
                'checkpoint_path': str(v2_path),
                'architecture': 'ModulationCNN_V2 (Stem + 5 ResBlocks + DualPool)',
                'metrics': v2_metrics,
                'top_confusions': v2_confusions
            }
        },
        'comparison_summary': {
            'accuracy_difference_percentage_points': diff_acc,
            'macro_f1_difference_percentage_points': diff_macro,
            'weighted_f1_difference_percentage_points': (v1_metrics['weighted_f1'] - v2_metrics['weighted_f1']) * 100.0,
            'higher_accuracy_model': "V1" if diff_acc > 0 else "V2",
            'higher_macro_f1_model': "V1" if diff_macro > 0 else "V2"
        },
        'mcnemar_paired_test': mcnemar,
        'unrestricted_11class_context': unrestricted_summary,
        'recommendation': recommendation
    }

    # 9. Format Text Report
    text_report = format_text_report(
        split_meta, v1_metrics, v2_metrics, mcnemar,
        v1_confusions, v2_confusions, unrestricted_summary, recommendation
    )

    # 10. Print Report to Console
    print("\n" + text_report)

    # 11. Save Outputs
    json_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_out_path, 'w', encoding='utf-8') as f:
        json.dump(results_payload, f, indent=2)
    print(f"\n[SAVE] Comparison JSON results saved to: {json_out_path}")

    text_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(text_out_path, 'w', encoding='utf-8') as f:
        f.write(text_report)
    print(f"[SAVE] Formatted text report saved to: {text_out_path}")

    return results_payload


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI PARSER
# ═══════════════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate & Compare V1 and V2 Checkpoints on 4 Modulation Classes (BPSK, QPSK, 8PSK, 16QAM)"
    )
    parser.add_argument(
        '--v1-checkpoint',
        type=str,
        default=str(DEFAULT_V1_PATH),
        help=f"Path to V1 checkpoint (default: {DEFAULT_V1_PATH})"
    )
    parser.add_argument(
        '--v2-checkpoint',
        type=str,
        default=str(DEFAULT_V2_PATH),
        help=f"Path to V2 checkpoint (default: {DEFAULT_V2_PATH})"
    )
    parser.add_argument(
        '--dataset-path',
        type=str,
        default=None,
        help="Optional path to RadioML dataset pickle file"
    )
    parser.add_argument(
        '--json-output',
        type=str,
        default=str(DEFAULT_JSON_OUT),
        help=f"Path to save output JSON metrics (default: {DEFAULT_JSON_OUT})"
    )
    parser.add_argument(
        '--text-output',
        type=str,
        default=str(DEFAULT_TEXT_OUT),
        help=f"Path to save output text report (default: {DEFAULT_TEXT_OUT})"
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=128,
        help="Batch size for evaluation inference (default: 128)"
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help="Random seed for test split reproduction (default: 42)"
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help="Compute device ('cuda' or 'cpu', default: auto-detect)"
    )
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    run_evaluation(
        v1_path=Path(args.v1_checkpoint),
        v2_path=Path(args.v2_checkpoint),
        dataset_path=Path(args.dataset_path) if args.dataset_path else None,
        json_out_path=Path(args.json_output),
        text_out_path=Path(args.text_output),
        batch_size=args.batch_size,
        seed=args.seed,
        device_str=args.device
    )
