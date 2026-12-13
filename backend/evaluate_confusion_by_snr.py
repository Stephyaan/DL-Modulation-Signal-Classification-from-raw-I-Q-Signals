"""
Diagnostic evaluation: per-SNR-group confusion matrices for the 11-class modulation classifier.

IMPORTANT — READ BEFORE MODIFYING:
  - Does NOT train the model.
  - Does NOT modify best_model.pt.
  - Does NOT modify train.py.
  - Does NOT modify the RadioML dataset.
  - Creates no files other than printing to stdout.

Usage (from the project root):
    backend\\venv\\Scripts\\python.exe backend\\evaluate_confusion_by_snr.py

Or from inside backend/:
    venv\\Scripts\\python.exe evaluate_confusion_by_snr.py

Class naming note
─────────────────
The RadioML 2016.10a pickle uses these 11 modulation names (matching label_config.py /
train.py / best_model.pt):

  Index │ Pickle / Training Name │ Equivalent user alias
  ──────┼────────────────────────┼──────────────────────
    0   │ 8PSK                   │ 8PSK
    1   │ AM-DSB                 │ AM-DSB-WC
    2   │ AM-SSB                 │ AM-SSB-SC
    3   │ BPSK                   │ BPSK
    4   │ CPFSK                  │ CPFSK
    5   │ GFSK                   │ GFSK
    6   │ PAM4                   │ PAM4
    7   │ QAM16                  │ 16QAM
    8   │ QAM64                  │ 64QAM
    9   │ QPSK                   │ QPSK
   10   │ WBFM                   │ WBFM

The class ordering in this script (and the confusion matrix) follows the TRAINING order
(alphabetical by training name), which is BPSK/QPSK/8PSK/… is NOT used because the
model was trained with the alphabetical order above.  The per-class F1 numbers match
classification_report.json exactly when the correct order is used.
"""

import sys
from pathlib import Path
from collections import defaultdict

# ─── venv bootstrap (lets you run the script without activating venv manually) ──
BACKEND_DIR = Path(__file__).resolve().parent
_venv_python = BACKEND_DIR / "venv" / "Scripts" / "python.exe"

try:
    import torch
    import numpy as np
except ImportError:
    if _venv_python.exists() and Path(sys.executable).resolve() != _venv_python.resolve():
        import subprocess
        sys.exit(subprocess.run(
            [str(_venv_python), str(Path(__file__).resolve())] + sys.argv[1:]
        ).returncode)
    raise

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from data.radioml_loader import RadioMLLoader
from data.preprocessor import SignalPreprocessor
from models.cnn_classifier import ModulationCNN
from config.label_config import MODULATION_CLASSES, NUM_CLASSES
from config.preprocessing_config import TARGET_LENGTH


# ════════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION  (do NOT change to preserve bit-exact split with train.py)
# ════════════════════════════════════════════════════════════════════════════════

DATA_PATH  = BACKEND_DIR / "data" / "radioml" / "RML2016.10a_dict.pkl"
MODEL_PATH = BACKEND_DIR / "models" / "best_model.pt"

RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
# test = everything after train + val

BATCH_SIZE = 256

# Training class order — MUST match label_config.py / train.py exactly
CLASSES = MODULATION_CLASSES   # ['8PSK','AM-DSB','AM-SSB','BPSK','CPFSK',
                                #  'GFSK','PAM4','QAM16','QAM64','QPSK','WBFM']
assert len(CLASSES) == NUM_CLASSES

# ── SNR Groups ───────────────────────────────────────────────────────────────
SNR_GROUPS = {
    "Very Low SNR  (-20 → -6 dB)": list(range(-20, -4, 2)),   # -20,-18,...,-6
    "Moderate SNR  ( -4 → -2 dB)": [-4, -2],
    "High SNR      (  0 → +18 dB)": list(range(0, 20, 2)),    #  0, 2,...,+18
}

# ── Display alias mapping (for confusion pair reporting) ─────────────────────
ALIAS = {
    "8PSK":   "8PSK",
    "AM-DSB": "AM-DSB-WC",
    "AM-SSB": "AM-SSB-SC",
    "BPSK":   "BPSK",
    "CPFSK":  "CPFSK",
    "GFSK":   "GFSK",
    "PAM4":   "PAM4",
    "QAM16":  "16QAM",
    "QAM64":  "64QAM",
    "QPSK":   "QPSK",
    "WBFM":   "WBFM",
}

# Helper: class-index lookup
CLS_IDX = {cls: i for i, cls in enumerate(CLASSES)}

# ── Specific confusion pairs of interest (actual-name → predicted-name) ──────
CONFUSION_PAIRS_OF_INTEREST = [
    ("QAM16",  "QAM64"),   # 16QAM → 64QAM
    ("QAM16",  "AM-SSB"),  # 16QAM → AM-SSB-SC
    ("QAM64",  "QAM16"),   # 64QAM → 16QAM
    ("WBFM",   "AM-DSB"),  # WBFM  → AM-DSB-WC
    ("WBFM",   "AM-SSB"),  # WBFM  → AM-SSB-SC
    ("BPSK",   "AM-SSB"),  # BPSK  → AM-SSB-SC
    ("CPFSK",  "AM-SSB"),  # CPFSK → AM-SSB-SC
    ("GFSK",   "AM-SSB"),  # GFSK  → AM-SSB-SC
    ("QPSK",   "AM-SSB"),  # QPSK  → AM-SSB-SC
    ("PAM4",   "AM-SSB"),  # PAM4  → AM-SSB-SC
]


# ════════════════════════════════════════════════════════════════════════════════
#  PRINTING HELPERS
# ════════════════════════════════════════════════════════════════════════════════

def divider(char="═", width=78):
    print(char * width)

def section(title, char="═"):
    divider(char)
    print(f"  {title}")
    divider(char)

def print_confusion_matrix(cm: np.ndarray, labels: list, title: str):
    """Pretty-print an NxN confusion matrix with row/col headers."""
    N = len(labels)
    col_w = 7          # column width for each cell
    lbl_w = 10         # row label width

    # Alias labels for compact display
    disp = [ALIAS.get(l, l) for l in labels]

    print(f"\n  {title}")
    print("  " + "-" * (lbl_w + N * col_w + 2))

    # Header row
    header = f"  {'Actual':>{lbl_w}} │"
    for d in disp:
        header += f" {d:>{col_w-1}}"
    header += f"  │ {'Total':>{col_w-1}}"
    print(header)
    print("  " + "-" * (lbl_w + N * col_w + 2))

    # Data rows
    for i, (lbl, row) in enumerate(zip(labels, cm)):
        row_total = row.sum()
        line = f"  {ALIAS.get(lbl, lbl):>{lbl_w}} │"
        for j, val in enumerate(row):
            marker = "*" if i == j else " "
            line += f"{marker}{val:>{col_w-1}}"
        line += f"  │ {row_total:>{col_w-1}}"
        print(line)

    print("  " + "-" * (lbl_w + N * col_w + 2))

    # Column totals
    col_totals = cm.sum(axis=0)
    footer = f"  {'Total':>{lbl_w}} │"
    for t in col_totals:
        footer += f" {t:>{col_w-1}}"
    footer += f"  │ {cm.sum():>{col_w-1}}"
    print(footer)
    print("  (*  = correct diagonal)")


def print_per_class_report(labels: list, cm: np.ndarray, group_name: str):
    """Compute and print per-class Precision, Recall, F1 from a confusion matrix."""
    N = len(labels)
    print(f"\n  Per-Class Report — {group_name}")
    print(f"  {'Class':<14} {'Alias':<14} {'Precision':>10} {'Recall':>9} {'F1-Score':>9} "
          f"{'Support':>9} {'Correct':>9}")
    print("  " + "-" * 76)

    worst = []
    for i, lbl in enumerate(labels):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp   # others predicted as i
        fn = cm[i, :].sum() - tp   # i's that were not caught

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        sup  = cm[i, :].sum()

        print(f"  {lbl:<14} {ALIAS.get(lbl, lbl):<14} "
              f"{prec:>9.2%} {rec:>9.2%} {f1:>9.2%} "
              f"{sup:>9,d} {tp:>9,d}")
        worst.append((lbl, rec, f1, sup))

    # Macro averages
    print("  " + "-" * 76)
    macro_p = sum(
        (cm[i, i] / max(cm[:, i].sum(), 1)) for i in range(N)
    ) / N
    macro_r = sum(
        (cm[i, i] / max(cm[i, :].sum(), 1)) for i in range(N)
    ) / N
    macro_f1 = (2 * macro_p * macro_r) / (macro_p + macro_r) if (macro_p + macro_r) > 0 else 0
    total    = cm.sum()
    correct  = cm.diagonal().sum()
    print(f"  {'Macro Avg':<14} {'':<14} {macro_p:>9.2%} {macro_r:>9.2%} "
          f"{macro_f1:>9.2%} {total:>9,d} {correct:>9,d}")
    print(f"  Accuracy: {correct:,d} / {total:,d} = {correct/total:.2%}")

    return worst


# ════════════════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════════════════

def main():
    section("SNR-GROUP CONFUSION MATRIX DIAGNOSTIC")
    print(f"  Model   : {MODEL_PATH}")
    print(f"  Dataset : {DATA_PATH}")
    print(f"  Classes : {CLASSES}")
    print()

    # ── Sanity checks ────────────────────────────────────────────────────────
    for path, label in [(DATA_PATH, "RadioML pickle"), (MODEL_PATH, "best_model.pt")]:
        if not path.exists():
            print(f"[ERROR] {label} not found:\n  {path}")
            return

    # ── 1. Load dataset ──────────────────────────────────────────────────────
    print("[STEP 1] Loading RadioML 2016.10A dataset …")
    loader = RadioMLLoader(classes=CLASSES)
    if not loader.load_dataset():
        print("[ERROR] Dataset load failed.")
        return

    # ── 2. Build X / y / snrs arrays — identical approach to evaluate_by_snr.py
    print("\n[STEP 2] Extracting signals (preserving SNR labels) …")
    X_list, y_list, snr_list = [], [], []

    for class_idx, mod_name in enumerate(CLASSES):
        for snr in loader.snrs:
            key = (mod_name, snr)
            if key not in loader.data:
                # class name not found in pickle — should not happen if CLASSES
                # matches MODULATION_CLASSES from label_config.py
                continue
            for signal in loader.data[key]:
                # RadioML stores (2, N); convert to (N, 2)
                X_list.append(signal.T)
                y_list.append(class_idx)
                snr_list.append(snr)

    X    = np.array(X_list,   dtype=np.float32)
    y    = np.array(y_list,   dtype=np.int64)
    snrs = np.array(snr_list, dtype=np.int32)

    print(f"  Total samples     : {len(X):,d}")
    print(f"  Signal shape      : {X.shape}")
    unique_snrs = sorted(np.unique(snrs))
    print(f"  Unique SNRs       : {unique_snrs}")
    class_counts = {CLASSES[i]: int((y == i).sum()) for i in range(NUM_CLASSES)}
    print(f"  Samples per class : {class_counts}")

    # ── 3. Recreate EXACT train/val/test split used by train.py ─────────────
    print("\n[STEP 3] Recreating deterministic 70/15/15 split (seed=42) …")
    np.random.seed(RANDOM_SEED)
    perm = np.random.permutation(len(X))
    X, y, snrs = X[perm], y[perm], snrs[perm]

    train_size  = int(len(X) * TRAIN_RATIO)
    val_size    = int(len(X) * VAL_RATIO)
    test_start  = train_size + val_size

    X_test    = X[test_start:]
    y_test    = y[test_start:]
    snrs_test = snrs[test_start:]

    print(f"  Train : {train_size:,d}")
    print(f"  Val   : {val_size:,d}")
    print(f"  Test  : {len(X_test):,d}")

    # ── 4. Preprocess — ONE window per sample (preserves 1:1 SNR mapping) ───
    print("\n[STEP 4] Preprocessing test signals (one window per sample) …")
    preprocessor = SignalPreprocessor(target_length=TARGET_LENGTH)

    X_proc = np.array(
        [preprocessor.preprocess_iq(sig)[0] for sig in X_test],
        dtype=np.float32
    )
    print(f"  Preprocessed shape: {X_proc.shape}")

    # ── 5. Load model ────────────────────────────────────────────────────────
    print(f"\n[STEP 5] Loading model: {MODEL_PATH.name} …")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    model = ModulationCNN(num_classes=NUM_CLASSES)
    model.to(device)

    ckpt = torch.load(MODEL_PATH, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)

    model.eval()
    print("  Model loaded and set to eval() mode.")

    # ── 6. Inference ─────────────────────────────────────────────────────────
    print("\n[STEP 6] Running inference on entire test set …")
    all_preds  = []
    all_labels = []
    all_snrs   = []

    with torch.no_grad():
        for start in range(0, len(X_proc), BATCH_SIZE):
            end     = min(start + BATCH_SIZE, len(X_proc))
            inputs  = torch.tensor(X_proc[start:end],  dtype=torch.float32).to(device)
            outputs = model(inputs)
            preds   = torch.argmax(outputs, dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(y_test[start:end])
            all_snrs.extend(snrs_test[start:end])

    all_preds  = np.array(all_preds,  dtype=np.int64)
    all_labels = np.array(all_labels, dtype=np.int64)
    all_snrs   = np.array(all_snrs,   dtype=np.int32)

    overall_correct  = (all_preds == all_labels).sum()
    overall_total    = len(all_labels)
    overall_accuracy = overall_correct / overall_total

    print(f"\n  Overall accuracy : {overall_correct:,d} / {overall_total:,d} "
          f"= {overall_accuracy:.2%}  (expected ≈56.14%)")

    # ════════════════════════════════════════════════════════════════════════
    #  7 + 8 + 9 — Per-SNR-group analysis
    # ════════════════════════════════════════════════════════════════════════
    print()
    divider()
    print("  PER-SNR-GROUP ANALYSIS")
    divider()

    group_summaries = {}   # group_name → {accuracy, cm, worst_classes}

    for group_name, snr_values in SNR_GROUPS.items():
        snr_set = set(snr_values)
        mask    = np.isin(all_snrs, list(snr_set))

        g_labels = all_labels[mask]
        g_preds  = all_preds[mask]
        g_total  = mask.sum()
        g_correct = (g_labels == g_preds).sum()

        if g_total == 0:
            print(f"\n  *** No test samples found for {group_name} ***")
            continue

        g_accuracy = g_correct / g_total

        # 11×11 confusion matrix
        cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        for true_lbl, pred_lbl in zip(g_labels, g_preds):
            cm[true_lbl, pred_lbl] += 1

        # ── Print group header ────────────────────────────────────────────
        print()
        divider("─")
        print(f"  GROUP: {group_name}")
        divider("─")
        print(f"  Samples  : {g_total:,d}")
        print(f"  Correct  : {g_correct:,d}")
        print(f"  Accuracy : {g_accuracy:.2%}")

        # ── Confusion matrix ──────────────────────────────────────────────
        print_confusion_matrix(cm, CLASSES, f"Confusion Matrix — {group_name}")

        # ── Per-class report ──────────────────────────────────────────────
        worst = print_per_class_report(CLASSES, cm, group_name)

        group_summaries[group_name] = {
            "accuracy":     g_accuracy,
            "correct":      g_correct,
            "total":        g_total,
            "cm":           cm,
            "worst_classes": worst,
        }

        # ── Specific confusion pairs ──────────────────────────────────────
        print(f"\n  Specific Confusion Pairs — {group_name}")
        print(f"  {'Actual':<14} {'→ Predicted':<14} {'Count':>7}  "
              f"{'Row%':>7}  {'Alias'}")
        print("  " + "-" * 65)
        for (actual_name, pred_name) in CONFUSION_PAIRS_OF_INTEREST:
            if actual_name not in CLS_IDX or pred_name not in CLS_IDX:
                continue
            ai  = CLS_IDX[actual_name]
            pi  = CLS_IDX[pred_name]
            cnt = cm[ai, pi]
            row_total_act = cm[ai, :].sum()
            pct = cnt / row_total_act if row_total_act > 0 else 0.0
            actual_alias  = ALIAS.get(actual_name, actual_name)
            pred_alias    = ALIAS.get(pred_name,   pred_name)
            flag = "  ← HIGH" if pct > 0.15 else ""
            print(f"  {actual_name:<14} → {pred_name:<14} {cnt:>7,d}  "
                  f"{pct:>7.2%}  {actual_alias} → {pred_alias}{flag}")

    # ════════════════════════════════════════════════════════════════════════
    #  10 — Worst performers in High-SNR group
    # ════════════════════════════════════════════════════════════════════════
    high_snr_key = "High SNR      (  0 → +18 dB)"
    if high_snr_key in group_summaries:
        print()
        divider()
        print("  WORST-PERFORMING CLASSES IN HIGH-SNR GROUP (SNR ≥ 0 dB)")
        divider()

        hs = group_summaries[high_snr_key]
        print(f"  High-SNR Accuracy: {hs['accuracy']:.2%}  "
              f"({hs['correct']:,d} / {hs['total']:,d} correct)\n")

        worst_sorted = sorted(hs["worst_classes"], key=lambda x: x[1])  # sort by recall
        print(f"  {'Rank':<5} {'Class':<14} {'Alias':<14} {'Recall':>9} {'F1':>9}")
        print("  " + "-" * 55)
        for rank, (lbl, rec, f1, sup) in enumerate(worst_sorted, 1):
            flag = "  *** SEVERE" if rec < 0.50 else ("  * Low" if rec < 0.75 else "")
            print(f"  {rank:<5} {lbl:<14} {ALIAS.get(lbl, lbl):<14} "
                  f"{rec:>9.2%} {f1:>9.2%}{flag}")

    # ════════════════════════════════════════════════════════════════════════
    #  12 — Automated interpretation
    # ════════════════════════════════════════════════════════════════════════
    print()
    divider()
    print("  AUTOMATED INTERPRETATION")
    divider()

    # Collect high-SNR and very-low-SNR summaries for comparison
    hs_summary  = group_summaries.get("High SNR      (  0 → +18 dB)", {})
    vls_summary = group_summaries.get("Very Low SNR  (-20 → -6 dB)", {})

    hs_acc  = hs_summary.get("accuracy", 0)
    vls_acc = vls_summary.get("accuracy", 0)

    print(f"\n  SNR Group Accuracy Summary:")
    for gname, gs in group_summaries.items():
        print(f"    {gname}: {gs['accuracy']:.2%}")
    print()

    if hs_acc >= 0.80:
        print("  ✓ HIGH-SNR ACCURACY IS STRONG (≥80%).")
        print("    → The model CAN discriminate modulation types well under")
        print("      favourable channel conditions.")
    elif hs_acc >= 0.65:
        print("  △ HIGH-SNR ACCURACY IS MODERATE (65–80%).")
        print("    → Some class-level confusion persists even at high SNR.")
    else:
        print("  ✗ HIGH-SNR ACCURACY IS POOR (<65%).")
        print("    → Significant class-level confusion exists regardless of SNR.")

    print()
    if hs_acc > 0 and vls_acc > 0:
        gap = hs_acc - vls_acc
        if gap > 0.40:
            print(f"  ✓ LARGE SNR GAP: High-SNR accuracy is {gap:.1%} higher than")
            print(f"    Very-Low-SNR accuracy ({vls_acc:.2%} → {hs_acc:.2%}).")
            print("    → The primary performance bottleneck is LOW-SNR ROBUSTNESS.")
            print("    → Recommended next steps:")
            print("      1. SNR-aware data augmentation (add very low-SNR samples).")
            print("      2. Curriculum learning: train on easy SNRs first, then hard.")
            print("      3. Noise-injection regularisation during training.")
        elif gap > 0.15:
            print(f"  △ MODERATE SNR GAP ({gap:.1%}).")
            print("    → Both low-SNR noise AND residual class confusion contribute.")
        else:
            print(f"  ✗ SMALL SNR GAP ({gap:.1%}). Accuracy is similarly low across SNRs.")
            print("    → This suggests the model is NOT learning class-discriminative")
            print("      features, regardless of SNR.")

    # Check high-SNR confusion specifically for AM-SSB
    if hs_summary:
        hs_cm = hs_summary["cm"]
        amssb_idx = CLS_IDX.get("AM-SSB", -1)
        if amssb_idx >= 0:
            # Sum of all off-diagonal predictions into AM-SSB column (excluding AM-SSB itself)
            false_amssb = hs_cm[:, amssb_idx].sum() - hs_cm[amssb_idx, amssb_idx]
            total_hs    = hs_cm.sum()
            pct_false   = false_amssb / total_hs if total_hs > 0 else 0
            print()
            if pct_false > 0.05:
                print(f"  ✗ HIGH-SNR AM-SSB COLUMN POLLUTION: {false_amssb:,d} samples "
                      f"({pct_false:.1%} of test) are NON-AM-SSB signals incorrectly")
                print("    predicted as AM-SSB even at high SNR.")
                print("    → This is a CLASS SEPARABILITY / FEATURE OVERLAP problem,")
                print("      not purely a noise problem.  Investigate:")
                print("      - Whether the AM-SSB preprocessing path is correct.")
                print("      - Whether feature engineering (e.g. spectral moments,")
                print("        higher-order statistics) could help distinguish it.")
                print("      - Whether training class balance is skewed toward AM-SSB.")
            else:
                print(f"  ✓ AM-SSB column pollution at High SNR is LOW ({pct_false:.1%}).")
                print("    → The AM-SSB confusion is primarily a low-SNR artefact.")

    print()
    divider()
    print("  EVALUATION COMPLETE")
    divider()


if __name__ == "__main__":
    main()
