"""
Evaluate the existing trained modulation model by SNR.

This script:
1. Loads the real RadioML RML2016.10a dataset.
2. Recreates the exact train/validation/test split used by train.py.
3. Loads the existing best_model.pt.
4. Evaluates ONLY the test set using the exact SignalPreprocessor pipeline.
5. Reports accuracy separately for every SNR level.

IMPORTANT:
- Does NOT train the model.
- Does NOT modify best_model.pt.
- Does NOT modify the dataset.
"""

import os
import sys
from pathlib import Path
from collections import defaultdict

# ---------------------------------------------------------
# Ensure dependencies / virtual environment
# ---------------------------------------------------------
CURRENT_DIR = Path(__file__).resolve().parent
venv_python = CURRENT_DIR / "venv" / "Scripts" / "python.exe"

try:
    import torch
    import numpy as np
except ImportError:
    if venv_python.exists() and Path(sys.executable).resolve() != venv_python.resolve():
        import subprocess
        result = subprocess.run([str(venv_python), str(Path(__file__).resolve())] + sys.argv[1:])
        sys.exit(result.returncode)
    else:
        raise

if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from data.radioml_loader import RadioMLLoader
from data.preprocessor import SignalPreprocessor
from models.cnn_classifier import ModulationCNN
from config.label_config import MODULATION_CLASSES, NUM_CLASSES
from config.preprocessing_config import TARGET_LENGTH

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

DATA_PATH = CURRENT_DIR / "data" / "radioml" / "RML2016.10a_dict.pkl"
MODEL_PATH = CURRENT_DIR / "models" / "best_model.pt"

CLASSES = MODULATION_CLASSES

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

BATCH_SIZE = 256


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    print("=" * 70)
    print("RadioML Accuracy by SNR")
    print("=" * 70)

    print("\nDataset:")
    print(DATA_PATH)

    print("\nModel:")
    print(MODEL_PATH)

    # -----------------------------------------------------
    # Check files
    # -----------------------------------------------------

    if not DATA_PATH.exists():
        print("\nERROR: RadioML dataset not found.")
        print(DATA_PATH)
        return

    if not MODEL_PATH.exists():
        print("\nERROR: Model checkpoint not found.")
        print(MODEL_PATH)
        return

    # -----------------------------------------------------
    # Load dataset
    # -----------------------------------------------------

    print("\nLoading RadioML dataset...")
    loader = RadioMLLoader(classes=CLASSES)
    if not loader.load_dataset():
        print("\nERROR: Failed to load dataset from pickle.")
        return

    # Extract signals while tracking SNR for each sample
    X_list = []
    y_list = []
    snr_list = []

    for class_idx, mod_class in enumerate(CLASSES):
        for snr in loader.snrs:
            key = (mod_class, snr)
            if key not in loader.data:
                continue

            signals = loader.data[key]
            for signal in signals:
                # RadioML stores signals as (2, N) - transpose to (N, 2)
                X_list.append(signal.T)
                y_list.append(class_idx)
                snr_list.append(snr)

    X = np.array(X_list)
    y = np.array(y_list)
    snrs = np.array(snr_list)

    print(f"Total samples: {len(X)}")
    print(f"Signal shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"SNR array shape: {snrs.shape}")

    # -----------------------------------------------------
    # Recreate EXACT split used by train.py
    # -----------------------------------------------------

    print("\nRecreating train/validation/test split...")
    print(f"Random seed: {RANDOM_SEED}")

    np.random.seed(RANDOM_SEED)

    indices = np.random.permutation(len(X))

    X = X[indices]
    y = y[indices]
    snrs = snrs[indices]

    train_size = int(len(X) * TRAIN_RATIO)
    val_size = int(len(X) * VAL_RATIO)
    test_start = train_size + val_size

    X_test = X[test_start:]
    y_test = y[test_start:]
    snrs_test = snrs[test_start:]

    print(f"Train samples: {train_size}")
    print(f"Validation samples: {val_size}")
    print(f"Test samples: {len(X_test)}")

    # -----------------------------------------------------
    # Preprocess test signals with exact training pipeline
    # -----------------------------------------------------
    print("\nPreprocessing test signals using SignalPreprocessor...")
    preprocessor = SignalPreprocessor(target_length=TARGET_LENGTH)
    
    # Preprocess each test sample (normalization + windowing)
    X_test_proc = np.array([preprocessor.preprocess_iq(s)[0] for s in X_test])
    print(f"Preprocessed test tensor shape: {X_test_proc.shape}")

    # -----------------------------------------------------
    # Load model
    # -----------------------------------------------------

    print("\nLoading existing model...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = ModulationCNN(num_classes=NUM_CLASSES)
    model.to(device)

    checkpoint = torch.load(MODEL_PATH, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    print("Model loaded successfully.")

    # -----------------------------------------------------
    # Evaluate
    # -----------------------------------------------------

    print("\nEvaluating test set by SNR...")

    total_correct = 0
    total_samples = 0

    snr_correct = defaultdict(int)
    snr_total = defaultdict(int)
    snr_class_correct = defaultdict(lambda: defaultdict(int))
    snr_class_total = defaultdict(lambda: defaultdict(int))

    with torch.no_grad():
        for start in range(0, len(X_test_proc), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(X_test_proc))

            batch_X = X_test_proc[start:end]
            batch_y = y_test[start:end]
            batch_snr = snrs_test[start:end]

            inputs = torch.tensor(batch_X, dtype=torch.float32, device=device)
            labels = torch.tensor(batch_y, dtype=torch.long, device=device)

            outputs = model(inputs)
            predictions = torch.argmax(outputs, dim=1)

            correct = (predictions == labels)

            total_correct += correct.sum().item()
            total_samples += len(labels)

            predictions_np = predictions.cpu().numpy()
            labels_np = labels.cpu().numpy()
            snr_np = np.asarray(batch_snr)

            for i in range(len(labels_np)):
                snr = snr_np[i]
                true_label = labels_np[i]
                predicted_label = predictions_np[i]

                snr_total[snr] += 1
                if true_label == predicted_label:
                    snr_correct[snr] += 1
                    snr_class_correct[snr][true_label] += 1

                snr_class_total[snr][true_label] += 1

    # -----------------------------------------------------
    # Overall accuracy
    # -----------------------------------------------------

    overall_accuracy = (total_correct / total_samples if total_samples > 0 else 0)

    print("\n" + "=" * 70)
    print("OVERALL TEST RESULT")
    print("=" * 70)

    print(f"Correct:  {total_correct}")
    print(f"Total:    {total_samples}")
    print(f"Accuracy: {overall_accuracy * 100:.2f}%")

    # -----------------------------------------------------
    # Accuracy by SNR
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("ACCURACY BY SNR")
    print("=" * 70)

    print(
        f"{'SNR (dB)':>10} "
        f"{'Correct':>10} "
        f"{'Total':>10} "
        f"{'Accuracy':>12}"
    )

    print("-" * 70)

    sorted_snrs = sorted(snr_total.keys(), key=lambda x: float(x))

    for snr in sorted_snrs:
        correct = snr_correct[snr]
        total = snr_total[snr]
        accuracy = (correct / total if total > 0 else 0)

        print(
            f"{str(snr):>10} "
            f"{correct:>10} "
            f"{total:>10} "
            f"{accuracy * 100:>11.2f}%"
        )

    # -----------------------------------------------------
    # Best / worst SNR
    # -----------------------------------------------------

    snr_results = []
    for snr in sorted_snrs:
        total = snr_total[snr]
        if total == 0:
            continue
        accuracy = snr_correct[snr] / total
        snr_results.append((float(snr), accuracy, snr_correct[snr], total))

    if snr_results:
        best_snr = max(snr_results, key=lambda x: x[1])
        worst_snr = min(snr_results, key=lambda x: x[1])

        print("\n" + "=" * 70)
        print("SNR SUMMARY")
        print("=" * 70)

        print(f"Best SNR:  {best_snr[0]:g} dB -> {best_snr[1] * 100:.2f}%")
        print(f"Worst SNR: {worst_snr[0]:g} dB -> {worst_snr[1] * 100:.2f}%")

    print("\n" + "=" * 70)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()