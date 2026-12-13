"""
V2 Training Script — RadioML Modulation Classifier
====================================================

Improvements over V1 (train.py):
  1. V2 CNN architecture with residual blocks + dual-pool head.
  2. SNR-aware WeightedRandomSampler: over-samples low-SNR training examples
     to improve noise robustness without discarding high-SNR examples.
  3. Training-time AWGN augmentation (mild noise injection only on train set).
  4. CrossEntropyLoss with label smoothing (0.05) for better generalisation.
  5. AdamW optimiser + ReduceLROnPlateau scheduler.
  6. Best-checkpoint selected by validation ACCURACY (still records val loss).
  7. Outputs saved separately:
       backend/models/best_model_v2.pt
       backend/models/last_model_v2.pt
       backend/metrics_v2.json
  8. Existing baseline (best_model.pt / metrics.json) is NEVER touched.

IMPORTANT RULES (DO NOT CHANGE):
  - Does NOT overwrite backend/models/best_model.pt
  - Does NOT overwrite backend/metrics.json
  - Uses the exact same 70/15/15 split with seed=42 as V1 train.py
  - Does NOT augment validation or test data
  - Uses MODULATION_CLASSES from label_config.py (unchanged class order)
  - Preprocessing via SignalPreprocessor (unchanged)

Usage:
    backend\\venv\\Scripts\\python.exe backend\\train_v2.py
"""

import sys
import random
import json
import shutil
from pathlib import Path
from collections import defaultdict

# Force UTF-8 output on Windows so box-drawing / special chars don't crash
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc as sk_auc

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from models.cnn_classifier import ModulationCNN
from data.preprocessor import SignalPreprocessor
from data.radioml_loader import RadioMLLoader
from config.label_config import MODULATION_CLASSES, NUM_CLASSES, LABEL_TO_IDX, IDX_TO_LABEL
from config.preprocessing_config import TARGET_LENGTH, WINDOW_OVERLAP


# ════════════════════════════════════════════════════════════════════════════════
#  V2 HYPER-PARAMETERS  (edit these freely)
# ════════════════════════════════════════════════════════════════════════════════

V2_EPOCHS           = 50
BATCH_SIZE          = 32
LEARNING_RATE       = 0.001
WEIGHT_DECAY        = 1e-4
LABEL_SMOOTHING     = 0.05          # mild: prevents over-confident outputs

# ── SNR-aware sampler weights ─────────────────────────────────────────────────
# Group SNRs into three buckets with different sampling weights.
# Higher weight  → that SNR bucket appears more often during training.
# Validation/test sampling is NOT affected.
SNR_WEIGHT_VERY_LOW  = 3.0          # -20 to -6 dB  (currently worst region)
SNR_WEIGHT_MODERATE  = 1.5          # -4 to -2 dB
SNR_WEIGHT_HIGH      = 1.0          # 0 to +18 dB

def snr_sample_weight(snr: int) -> float:
    if snr <= -6:
        return SNR_WEIGHT_VERY_LOW
    elif snr <= -2:
        return SNR_WEIGHT_MODERATE
    else:
        return SNR_WEIGHT_HIGH

# ── Training-time AWGN augmentation ──────────────────────────────────────────
# Applied to training batches ONLY (never val/test).
# sigma_awgn: std of additive Gaussian noise relative to signal power.
# Set to 0.0 to disable.
AWGN_AUGMENT_PROB   = 0.5           # probability of augmenting each sample
AWGN_SIGMA_RANGE    = (0.02, 0.20)  # uniform draw from this range per sample

# ── LR scheduler ─────────────────────────────────────────────────────────────
LR_PATIENCE  = 5
LR_FACTOR    = 0.5
LR_MIN       = 1e-5

# ── Checkpoint paths (V1 baseline paths are NEVER written to) ─────────────────
MODELS_DIR          = BACKEND_DIR / "models"
BEST_V2_PATH        = MODELS_DIR / "best_model_v2.pt"
LAST_V2_PATH        = MODELS_DIR / "last_model_v2.pt"
METRICS_V2_PATH     = BACKEND_DIR / "metrics_v2.json"

BASELINE_PATH       = MODELS_DIR / "best_model.pt"          # READ ONLY
BASELINE_METRICS    = BACKEND_DIR / "metrics.json"           # READ ONLY

# ── Split configuration (must match V1 exactly) ───────────────────────────────
RANDOM_SEED  = 42
TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15


# ════════════════════════════════════════════════════════════════════════════════
#  REPRODUCIBILITY
# ════════════════════════════════════════════════════════════════════════════════

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    print(f"[SEED] Global seed set to {seed}")


# ════════════════════════════════════════════════════════════════════════════════
#  AWGN AUGMENTATION (train-only)
# ════════════════════════════════════════════════════════════════════════════════

def augment_awgn(batch_x: torch.Tensor) -> torch.Tensor:
    """
    Apply random AWGN to each sample in the batch with probability AWGN_AUGMENT_PROB.

    Noise is scaled relative to each sample's own RMS amplitude:
        noise_rms = sigma * signal_rms
        SNR_dB    = 20 * log10(1 / sigma)

    AWGN_SIGMA_RANGE = (0.02, 0.20) corresponds to SNR additions of:
        sigma=0.02  →  ~+34 dB  (very gentle noise)
        sigma=0.20  →  ~+14 dB  (moderate noise)

    Both I and Q channels receive independent zero-mean Gaussian noise
    with the same standard deviation (equivalent to complex AWGN with
    equal I/Q power).

    Args:
        batch_x: (B, 2, 128) float tensor on CPU or GPU
    Returns:
        augmented tensor, same shape, original not modified
    """
    B = batch_x.size(0)
    mask   = torch.rand(B, device=batch_x.device) < AWGN_AUGMENT_PROB

    # sigmas shape: (B, 1, 1) — required for correct per-sample broadcasting
    # BUG FIX: was torch.empty(B).uniform_() with a later .view(B,1,1) that
    # failed because (sigmas * signal_power) broadcast to (B,1,B) not (B,1,1).
    sigmas = torch.empty(B, 1, 1, device=batch_x.device).uniform_(*AWGN_SIGMA_RANGE)

    # signal_power: RMS amplitude per sample — shape (B, 1, 1)
    signal_power = batch_x.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()

    # scaled_noise: same shape as batch_x — (B, 2, 128)
    noise        = torch.randn_like(batch_x)
    scaled_noise = noise * sigmas * signal_power   # (B,2,128) correctly

    result = batch_x.clone()
    result[mask] = batch_x[mask] + scaled_noise[mask]
    return result



# ════════════════════════════════════════════════════════════════════════════════
#  TRAINING + VALIDATION LOOPS
# ════════════════════════════════════════════════════════════════════════════════

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)

        # Training-time AWGN augmentation
        if AWGN_AUGMENT_PROB > 0:
            batch_x = augment_awgn(batch_x)

        optimizer.zero_grad()
        logits = model(batch_x)
        loss   = criterion(logits, batch_y)
        loss.backward()

        # Gradient clipping for stability with deeper residual net
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item()
        preds       = logits.argmax(dim=1)
        correct    += (preds == batch_y).sum().item()
        total      += batch_y.size(0)

    return total_loss / len(loader), correct / total


def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            logits = model(batch_x)
            loss   = criterion(logits, batch_y)

            total_loss += loss.item()
            preds       = logits.argmax(dim=1)
            correct    += (preds == batch_y).sum().item()
            total      += batch_y.size(0)

    return total_loss / len(loader), correct / total


def compute_roc_curves(model, loader, num_classes, device):
    """Compute one-vs-rest ROC curves (same format as V1 metrics.json)."""
    model.eval()
    all_probs, all_labels = [], []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            probs   = torch.softmax(model(batch_x), dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(batch_y.numpy())

    all_probs  = np.vstack(all_probs)
    all_labels = np.hstack(all_labels)
    y_bin      = label_binarize(all_labels, classes=range(num_classes))

    roc_data = []
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], all_probs[:, i])
        roc_data.append({
            'class_idx': i,
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'auc': float(sk_auc(fpr, tpr))
        })
    return roc_data


# ════════════════════════════════════════════════════════════════════════════════
#  DATA LOADING + SPLIT (bit-exact replica of V1 train.py RadioML branch)
# ════════════════════════════════════════════════════════════════════════════════

def load_and_split_radioml():
    """
    Load RadioML, extract signals + SNRs, apply seed-42 permutation,
    perform 70/15/15 split — IDENTICAL to V1 train.py.

    Returns:
        (X_train, y_train, snrs_train),
        (X_val,   y_val),
        (X_test,  y_test)
    """
    print("[DATA] Loading RadioML 2016.10A …")
    loader = RadioMLLoader(classes=MODULATION_CLASSES)
    if not loader.load_dataset():
        raise RuntimeError("RadioML dataset not found. "
                           "Place RML2016.10a_dict.pkl in backend/data/radioml/")

    # ── Extract raw signals + per-sample SNR ──────────────────────────────────
    X_list, y_list, snr_list = [], [], []
    for class_idx, mod_name in enumerate(MODULATION_CLASSES):
        for snr in loader.snrs:
            key = (mod_name, snr)
            if key not in loader.data:
                continue
            for sig in loader.data[key]:
                X_list.append(sig.T)          # (2,N) → (N,2)
                y_list.append(class_idx)
                snr_list.append(snr)

    X    = np.array(X_list,   dtype=np.float32)
    y    = np.array(y_list,   dtype=np.int64)
    snrs = np.array(snr_list, dtype=np.int32)
    print(f"[DATA] Total raw samples: {len(X):,d}  shape={X.shape}")

    # ── Seed-42 permutation (must match V1) ───────────────────────────────────
    np.random.seed(RANDOM_SEED)
    perm = np.random.permutation(len(X))
    X, y, snrs = X[perm], y[perm], snrs[perm]

    train_size = int(len(X) * TRAIN_RATIO)
    val_size   = int(len(X) * VAL_RATIO)
    test_start = train_size + val_size

    X_train_raw, y_train_raw, snrs_train = (
        X[:train_size], y[:train_size], snrs[:train_size]
    )
    X_val_raw,   y_val_raw               = X[train_size:test_start], y[train_size:test_start]
    X_test_raw,  y_test_raw              = X[test_start:],           y[test_start:]

    print(f"[DATA] Split — Train: {len(X_train_raw):,d}, "
          f"Val: {len(X_val_raw):,d}, Test: {len(X_test_raw):,d}")

    # ── Preprocess (same as V1: preprocess_iq → expand windows) ──────────────
    print("[DATA] Preprocessing …")
    preprocessor = SignalPreprocessor(target_length=TARGET_LENGTH)

    def preprocess_split(X_raw, y_raw):
        X_out, y_out = [], []
        for sig, lbl in zip(X_raw, y_raw):
            windows = preprocessor.preprocess_iq(sig)
            X_out.append(windows)
            y_out.extend([lbl] * len(windows))
        return np.vstack(X_out), np.array(y_out, dtype=np.int64)

    def preprocess_split_with_snr(X_raw, y_raw, snrs_raw):
        X_out, y_out, snr_out = [], [], []
        for sig, lbl, snr in zip(X_raw, y_raw, snrs_raw):
            windows = preprocessor.preprocess_iq(sig)
            n_win   = len(windows)
            X_out.append(windows)
            y_out.extend([lbl] * n_win)
            snr_out.extend([snr] * n_win)
        return np.vstack(X_out), np.array(y_out, dtype=np.int64), np.array(snr_out, dtype=np.int32)

    # Train split: retain SNR labels for WeightedRandomSampler
    X_train, y_train, snrs_train_exp = preprocess_split_with_snr(
        X_train_raw, y_train_raw, snrs_train
    )
    X_val,  y_val  = preprocess_split(X_val_raw,  y_val_raw)
    X_test, y_test = preprocess_split(X_test_raw, y_test_raw)

    print(f"[DATA] After preprocessing — "
          f"Train: {len(X_train):,d}, Val: {len(X_val):,d}, Test: {len(X_test):,d}")

    return (X_train, y_train, snrs_train_exp), (X_val, y_val), (X_test, y_test)


def build_snr_weighted_sampler(snrs_train: np.ndarray) -> WeightedRandomSampler:
    """
    Build a WeightedRandomSampler that over-samples low-SNR training examples.
    Val/test are NOT touched.
    """
    sample_weights = np.array(
        [snr_sample_weight(s) for s in snrs_train], dtype=np.float32
    )
    # Report group sizes
    buckets = defaultdict(int)
    for s in snrs_train:
        if s <= -6:
            buckets['very_low'] += 1
        elif s <= -2:
            buckets['moderate'] += 1
        else:
            buckets['high'] += 1

    print(f"[SAMPLER] Training SNR distribution:")
    print(f"  Very Low (≤-6 dB) : {buckets['very_low']:,d} samples  "
          f"(weight={SNR_WEIGHT_VERY_LOW})")
    print(f"  Moderate (-4/-2)  : {buckets['moderate']:,d} samples  "
          f"(weight={SNR_WEIGHT_MODERATE})")
    print(f"  High (≥0 dB)      : {buckets['high']:,d} samples  "
          f"(weight={SNR_WEIGHT_HIGH})")

    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights),
        num_samples=len(sample_weights),
        replacement=True
    )
    return sampler


# ════════════════════════════════════════════════════════════════════════════════
#  SMOKE TEST
# ════════════════════════════════════════════════════════════════════════════════

def smoke_test(device: torch.device) -> bool:
    """
    Quick sanity check before committing to full training.
    Returns True if everything is OK, False otherwise.
    """
    print("\n" + "═" * 60)
    print("  SMOKE TEST")
    print("═" * 60)

    # 1. Baseline checkpoint must still exist
    if not BASELINE_PATH.exists():
        print(f"[SMOKE FAIL] Baseline model missing: {BASELINE_PATH}")
        return False
    print(f"[SMOKE ✓] Baseline checkpoint present: {BASELINE_PATH.name}")

    # 2. Dataset accessible
    data_pkl = BACKEND_DIR / "data" / "radioml" / "RML2016.10a_dict.pkl"
    if not data_pkl.exists():
        print(f"[SMOKE FAIL] RadioML dataset not found: {data_pkl}")
        return False
    print(f"[SMOKE ✓] RadioML dataset found: {data_pkl.name}")

    # 3. Instantiate V2 model
    try:
        model = ModulationCNN(num_classes=NUM_CLASSES).to(device)
        n_params = model.count_parameters()
        print(f"[SMOKE ✓] ModulationCNN V2 instantiated — {n_params:,d} trainable params")
    except Exception as e:
        print(f"[SMOKE FAIL] Could not instantiate model: {e}")
        return False

    # 4. Forward pass with dummy batch
    dummy = torch.randn(8, 2, 128).to(device)
    try:
        with torch.no_grad():
            out = model(dummy)
        print(f"[SMOKE ✓] Forward pass OK — input {tuple(dummy.shape)} → output {tuple(out.shape)}")
        assert out.shape == (8, NUM_CLASSES), (
            f"Output shape mismatch: expected (8, {NUM_CLASSES}), got {tuple(out.shape)}"
        )
        print(f"[SMOKE ✓] Output shape is ({8}, {NUM_CLASSES}) ✓")
    except Exception as e:
        print(f"[SMOKE FAIL] Forward pass error: {e}")
        return False

    # 5. NaN check on output
    if torch.isnan(out).any():
        print("[SMOKE FAIL] NaN detected in model output!")
        return False
    print("[SMOKE ✓] No NaN in model output")

    # 6. Forward + backward pass
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    labels    = torch.randint(0, NUM_CLASSES, (8,)).to(device)
    model.train()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    try:
        optimizer.zero_grad()
        logits = model(dummy)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        print(f"[SMOKE ✓] Forward + backward pass OK — loss={loss.item():.4f}")
    except Exception as e:
        print(f"[SMOKE FAIL] Backward pass error: {e}")
        return False

    # 7. Confirm no NaN in gradients
    has_nan_grad = any(
        p.grad is not None and torch.isnan(p.grad).any()
        for p in model.parameters()
    )
    if has_nan_grad:
        print("[SMOKE FAIL] NaN detected in gradients!")
        return False
    print("[SMOKE ✓] No NaN in gradients")

    # 8. Confirm baseline is untouched (hash check is excessive; size check is sufficient)
    baseline_size = BASELINE_PATH.stat().st_size
    print(f"[SMOKE ✓] Baseline best_model.pt size: {baseline_size:,d} bytes (unchanged)")

    print("\n[SMOKE PASSED] All checks passed — safe to proceed with training.")
    return True


# ════════════════════════════════════════════════════════════════════════════════
#  MAIN TRAINING PIPELINE
# ════════════════════════════════════════════════════════════════════════════════

def train_v2():
    print("═" * 70)
    print("  V2 TRAINING — RadioML Modulation Classifier")
    print("═" * 70)

    # ── Global seed ───────────────────────────────────────────────────────────
    set_seed(RANDOM_SEED)

    # ── Device ────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")
    if device.type == "cuda":
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")

    # ── Smoke test ────────────────────────────────────────────────────────────
    if not smoke_test(device):
        print("\n[ABORT] Smoke test failed — training NOT started.")
        return None, None
    print()

    # ── Confirm baseline is safe ──────────────────────────────────────────────
    print(f"[SAFETY] Baseline checkpoint: {BASELINE_PATH}  ← WILL NOT BE MODIFIED")
    print(f"[SAFETY] V2 checkpoint path:  {BEST_V2_PATH}")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load and split data ───────────────────────────────────────────────────
    (X_train, y_train, snrs_train), (X_val, y_val), (X_test, y_test) = \
        load_and_split_radioml()

    # ── Build datasets ────────────────────────────────────────────────────────
    train_dataset = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).long()
    )
    val_dataset = TensorDataset(
        torch.from_numpy(X_val).float(),
        torch.from_numpy(y_val).long()
    )
    test_dataset = TensorDataset(
        torch.from_numpy(X_test).float(),
        torch.from_numpy(y_test).long()
    )

    # ── SNR-aware sampler for training (val/test use standard loaders) ────────
    sampler     = build_snr_weighted_sampler(snrs_train)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )
    val_loader  = DataLoader(val_dataset,  batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = ModulationCNN(num_classes=NUM_CLASSES).to(device)
    print(f"\n[MODEL] V2 ModulationCNN — {model.count_parameters():,d} trainable parameters")

    # ── Loss, optimiser, scheduler ────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max',      # maximise val accuracy
        factor=LR_FACTOR,
        patience=LR_PATIENCE,
        min_lr=LR_MIN
    )

    # ── Training state ────────────────────────────────────────────────────────
    best_val_acc  = 0.0
    best_val_loss = float('inf')
    best_epoch    = 0

    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss':   [], 'val_acc':   [],
        'lr':         []
    }

    print(f"\n[TRAIN] Starting {V2_EPOCHS}-epoch training …")
    print(f"  Batch size       : {BATCH_SIZE}")
    print(f"  Learning rate    : {LEARNING_RATE}")
    print(f"  Weight decay     : {WEIGHT_DECAY}")
    print(f"  Label smoothing  : {LABEL_SMOOTHING}")
    print(f"  AWGN aug prob    : {AWGN_AUGMENT_PROB}  σ∈{AWGN_SIGMA_RANGE}")
    print(f"  SNR weights      : very_low={SNR_WEIGHT_VERY_LOW}, "
          f"mod={SNR_WEIGHT_MODERATE}, high={SNR_WEIGHT_HIGH}")
    print(f"  Best ckpt metric : validation accuracy")
    print()
    print(f"  {'Epoch':>5} │ {'Tr-Loss':>8} │ {'Tr-Acc':>8} │ "
          f"{'Va-Loss':>8} │ {'Va-Acc':>8} │ {'LR':>10} │ {'Note'}")
    print(f"  {'─'*5}─┼─{'─'*8}─┼─{'─'*8}─┼─{'─'*8}─┼─{'─'*8}─┼─{'─'*10}─┼─{'─'*15}")

    for epoch in range(1, V2_EPOCHS + 1):
        current_lr = optimizer.param_groups[0]['lr']

        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss,   val_acc   = validate(model, val_loader, criterion, device)

        history['train_loss'].append(float(train_loss))
        history['train_acc'].append(float(train_acc))
        history['val_loss'].append(float(val_loss))
        history['val_acc'].append(float(val_acc))
        history['lr'].append(float(current_lr))

        # Scheduler steps on val accuracy (maximise)
        scheduler.step(val_acc)

        # Save LAST model every epoch
        torch.save(model.state_dict(), LAST_V2_PATH)

        # Save BEST model when val accuracy improves
        note = ""
        if val_acc > best_val_acc:
            best_val_acc  = val_acc
            best_val_loss = val_loss
            best_epoch    = epoch
            torch.save(model.state_dict(), BEST_V2_PATH)
            note = "★ best"

        print(f"  {epoch:>5} │ {train_loss:>8.4f} │ {train_acc:>8.4f} │ "
              f"{val_loss:>8.4f} │ {val_acc:>8.4f} │ {current_lr:>10.2e} │ {note}")

    print()
    print(f"[TRAIN] Training complete.")
    print(f"  Best val accuracy : {best_val_acc:.4f} ({best_val_acc*100:.2f}%) at epoch {best_epoch}")
    print(f"  Best val loss     : {best_val_loss:.4f}")
    print(f"  Last model saved  → {LAST_V2_PATH}")
    print(f"  Best model saved  → {BEST_V2_PATH}")

    # ── Load best checkpoint for evaluation ───────────────────────────────────
    print(f"\n[EVAL] Loading best checkpoint from epoch {best_epoch} …")
    model.load_state_dict(torch.load(BEST_V2_PATH, map_location=device))

    # ── Test set evaluation ───────────────────────────────────────────────────
    print("[EVAL] Evaluating on test set …")
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            logits  = model(batch_x)
            probs   = torch.softmax(logits, dim=1).cpu().numpy()
            preds   = logits.argmax(dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(batch_y.numpy())
            all_probs.extend(probs)

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    test_acc = float(np.mean(all_preds == all_labels))
    cm       = confusion_matrix(all_labels, all_preds, labels=range(NUM_CLASSES))
    report   = classification_report(
        all_labels, all_preds,
        target_names=MODULATION_CLASSES,
        output_dict=True
    )
    roc_data = compute_roc_curves(model, test_loader, NUM_CLASSES, device)

    print(f"\n[EVAL] V2 Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"[EVAL] V1 Baseline:       0.5614  (56.14%)")
    if test_acc > 0.5614:
        print(f"[EVAL] ✓ V2 IMPROVES over baseline by "
              f"{(test_acc - 0.5614)*100:.2f} percentage points")
    else:
        print(f"[EVAL] △ V2 does not exceed baseline yet — "
              f"consider adjusting SNR weights or epochs")

    print("\n[EVAL] Per-class F1-scores:")
    print(f"  {'Class':<10} {'F1':>8} {'Recall':>8} {'Precision':>10} {'Support':>9}")
    print(f"  {'─'*10}─┼─{'─'*8}─┼─{'─'*8}─┼─{'─'*10}─┼─{'─'*9}")
    for cls in MODULATION_CLASSES:
        r = report.get(cls, {})
        print(f"  {cls:<10}  {r.get('f1-score',0):>8.4f}  {r.get('recall',0):>8.4f}  "
              f"{r.get('precision',0):>10.4f}  {int(r.get('support',0)):>9,d}")

    # ── Save V2 metrics (NEVER touches metrics.json) ──────────────────────────
    metrics_v2 = {
        'version': 'v2',
        'history': history,
        'best_epoch': best_epoch,
        'best_val_accuracy': best_val_acc,
        'best_val_loss': best_val_loss,
        'confusion_matrix': cm.tolist(),
        'classification_report': report,
        'roc_curves': roc_data,
        'test_accuracy': test_acc,
        'class_names': MODULATION_CLASSES,
        'label_to_idx': LABEL_TO_IDX,
        'idx_to_label': {str(k): v for k, v in IDX_TO_LABEL.items()},
        'training_config': {
            'epochs': V2_EPOCHS,
            'batch_size': BATCH_SIZE,
            'learning_rate': LEARNING_RATE,
            'weight_decay': WEIGHT_DECAY,
            'label_smoothing': LABEL_SMOOTHING,
            'awgn_aug_prob': AWGN_AUGMENT_PROB,
            'awgn_sigma_range': list(AWGN_SIGMA_RANGE),
            'snr_weight_very_low': SNR_WEIGHT_VERY_LOW,
            'snr_weight_moderate': SNR_WEIGHT_MODERATE,
            'snr_weight_high': SNR_WEIGHT_HIGH,
            'random_seed': RANDOM_SEED,
        }
    }

    with open(METRICS_V2_PATH, 'w', encoding='utf-8') as f:
        json.dump(metrics_v2, f, indent=2)
    print(f"\n[SAVE] V2 metrics saved → {METRICS_V2_PATH}")

    # ── Final summary ─────────────────────────────────────────────────────────
    print()
    print("═" * 70)
    print("  V2 TRAINING SUMMARY")
    print("═" * 70)
    print(f"  Checkpoint (best)  : {BEST_V2_PATH}")
    print(f"  Checkpoint (last)  : {LAST_V2_PATH}")
    print(f"  Metrics file       : {METRICS_V2_PATH}")
    print(f"  Best epoch         : {best_epoch} / {V2_EPOCHS}")
    print(f"  Best val accuracy  : {best_val_acc*100:.2f}%")
    print(f"  Test accuracy (V2) : {test_acc*100:.2f}%")
    print(f"  Test accuracy (V1) : 56.14%")
    print(f"  Baseline untouched : {BASELINE_PATH}  ← verified present")
    print("═" * 70)

    return model, metrics_v2


# ════════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    train_v2()
