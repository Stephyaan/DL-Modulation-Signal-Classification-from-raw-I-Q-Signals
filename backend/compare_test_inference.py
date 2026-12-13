"""
Tensor-level Equivalence Comparison Script: Original vs. API Preprocessing & Inference.

Compares 11 actual RadioML 2016.10A test samples (one from each class) between:
  1. The ORIGINAL evaluation preprocessing path used by train.py
  2. The API CSV preprocessing path used by backend/main.py / backend/data/preprocessor.py

Verifies whether tensors immediately prior to CNN inference and resulting model predictions/probabilities
are numerically equivalent.
"""

import sys
from pathlib import Path

# Ensure dependencies: if executed with system Python where torch isn't installed,
# automatically delegate to backend virtual environment.
backend_dir = Path(__file__).resolve().parent
venv_python = backend_dir / "venv" / "Scripts" / "python.exe"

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

# Add backend directory to sys.path
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from config.label_config import MODULATION_CLASSES, NUM_CLASSES
from config.preprocessing_config import TARGET_LENGTH
from data.radioml_loader import RadioMLLoader
from data.preprocessor import SignalPreprocessor
from models.cnn_classifier import ModulationCNN


def run_comparison():
    print("=" * 80)
    print(" TENSOR-LEVEL PREPROCESSING & INFERENCE EQUIVALENCE TEST (11 CLASSES)")
    print("=" * 80)

    # 1. Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Compute device: {device}")

    # 2. Load model
    model_path = backend_dir / "models" / "best_model.pt"
    if not model_path.exists():
        print(f"[ERROR] Checkpoint not found at: {model_path}")
        sys.exit(1)

    print(f"[INFO] Loading model checkpoint from: {model_path}")
    model = ModulationCNN(num_classes=NUM_CLASSES)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # 3. Load RadioML dataset using exact train.py test split
    print("[INFO] Loading RadioML 2016.10A dataset...")
    loader = RadioMLLoader(classes=MODULATION_CLASSES)
    if not loader.load_dataset():
        print("[ERROR] Failed to load RadioML dataset.")
        sys.exit(1)

    seed = 42
    print(f"[INFO] Recreating test split (seed={seed}, ratios: 0.70 / 0.15 / 0.15)...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = loader.get_train_val_test_split(
        classes=MODULATION_CLASSES,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        random_seed=seed
    )
    print(f"[INFO] Split sizes — Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    preprocessor = SignalPreprocessor(target_length=TARGET_LENGTH)

    # Pick exactly one actual RadioML test sample per class
    test_samples_per_class = {}
    for idx, target_cls in enumerate(MODULATION_CLASSES):
        sample_indices = np.where(y_test == idx)[0]
        if len(sample_indices) == 0:
            print(f"[ERROR] No sample found for class {target_cls}")
            sys.exit(1)
        # Select first occurrence in test split
        selected_idx = sample_indices[0]
        test_samples_per_class[target_cls] = (X_test[selected_idx], selected_idx)

    # Metrics accumulators
    samples_matching_tensors = 0
    samples_mismatching_tensors = 0
    samples_matching_predictions = 0
    all_tensor_max_abs_diffs = []
    all_tensor_mean_abs_diffs = []
    all_prob_max_diffs = []

    np.set_printoptions(precision=6, suppress=True, linewidth=120)

    for i, target_cls in enumerate(MODULATION_CLASSES, start=1):
        sample_iq, sample_idx_in_test = test_samples_per_class[target_cls]

        # -------------------------------------------------------------
        # Path 1: ORIGINAL evaluation preprocessing path from train.py
        # -------------------------------------------------------------
        orig_windows = preprocessor.preprocess_iq(sample_iq)
        orig_tensor = torch.from_numpy(orig_windows).float().to(device)

        # -------------------------------------------------------------
        # Path 2: API CSV preprocessing path from backend/main.py
        # -------------------------------------------------------------
        # Construct in-memory CSV with header I,Q
        csv_lines = ["I,Q"]
        for row in sample_iq:
            csv_lines.append(f"{row[0]},{row[1]}")
        csv_content = "\n".join(csv_lines).encode("utf-8")

        api_iq_samples, _ = preprocessor.load_iq_csv(csv_content)
        api_windows = preprocessor.preprocess_iq(api_iq_samples)
        api_tensor = torch.from_numpy(api_windows).float().to(device)

        # -------------------------------------------------------------
        # Tensor Statistics & Comparison
        # -------------------------------------------------------------
        orig_min = float(orig_tensor.min().item())
        orig_max = float(orig_tensor.max().item())
        orig_mean = float(orig_tensor.mean().item())
        orig_std = float(orig_tensor.std().item())

        api_min = float(api_tensor.min().item())
        api_max = float(api_tensor.max().item())
        api_mean = float(api_tensor.mean().item())
        api_std = float(api_tensor.std().item())

        tensor_diff = torch.abs(orig_tensor - api_tensor)
        max_abs_diff = float(tensor_diff.max().item())
        mean_abs_diff = float(tensor_diff.mean().item())
        is_allclose = bool(torch.allclose(orig_tensor, api_tensor, atol=1e-6, rtol=1e-5))

        if is_allclose:
            samples_matching_tensors += 1
        else:
            samples_mismatching_tensors += 1

        all_tensor_max_abs_diffs.append(max_abs_diff)
        all_tensor_mean_abs_diffs.append(mean_abs_diff)

        # -------------------------------------------------------------
        # Neural Network Inference (model.eval() + torch.no_grad())
        # -------------------------------------------------------------
        with torch.no_grad():
            orig_outputs = model(orig_tensor)
            orig_probs = torch.softmax(orig_outputs, dim=1).cpu().numpy()[0]
            orig_pred_idx = int(np.argmax(orig_probs))
            orig_pred = MODULATION_CLASSES[orig_pred_idx]
            orig_conf = float(orig_probs[orig_pred_idx])

            api_outputs = model(api_tensor)
            api_probs = torch.softmax(api_outputs, dim=1).cpu().numpy()[0]
            api_pred_idx = int(np.argmax(api_probs))
            api_pred = MODULATION_CLASSES[api_pred_idx]
            api_conf = float(api_probs[api_pred_idx])

        if orig_pred == api_pred:
            samples_matching_predictions += 1

        prob_max_diff = float(np.max(np.abs(orig_probs - api_probs)))
        all_prob_max_diffs.append(prob_max_diff)

        # -------------------------------------------------------------
        # Diagnostic Print for Sample
        # -------------------------------------------------------------
        print("\n" + "-" * 80)
        print(f"Sample {i}/11 — Test Split Index {sample_idx_in_test}")
        print("-" * 80)
        print(f"Expected class: {target_cls}")
        print(f"Original tensor shape: {list(orig_tensor.shape)}")
        print(f"API tensor shape:      {list(api_tensor.shape)}")
        print()
        print("Original:")
        print(f"  min:  {orig_min:+.8f}")
        print(f"  max:  {orig_max:+.8f}")
        print(f"  mean: {orig_mean:+.8f}")
        print(f"  std:  {orig_std:+.8f}")
        print()
        print("API:")
        print(f"  min:  {api_min:+.8f}")
        print(f"  max:  {api_max:+.8f}")
        print(f"  mean: {api_mean:+.8f}")
        print(f"  std:  {api_std:+.8f}")
        print()
        print("Tensor:")
        print(f"  max absolute difference:  {max_abs_diff:.8e}")
        print(f"  mean absolute difference: {mean_abs_diff:.8e}")
        print(f"  allclose result:          {is_allclose}")
        print()
        print(f"Original prediction: {orig_pred}")
        print(f"API prediction:      {api_pred}")
        print()
        print(f"Original confidence: {orig_conf * 100:.4f}% ({orig_conf:.6f})")
        print(f"API confidence:      {api_conf * 100:.4f}% ({api_conf:.6f})")
        print()
        print("Original probabilities (11 classes):")
        print(" ", np.array2string(orig_probs, precision=6, floatmode='fixed', max_line_width=120))
        print("API probabilities (11 classes):")
        print(" ", np.array2string(api_probs, precision=6, floatmode='fixed', max_line_width=120))

    # -------------------------------------------------------------
    # Summary Calculations
    # -------------------------------------------------------------
    total_samples = len(MODULATION_CLASSES)
    overall_max_tensor_diff = float(max(all_tensor_max_abs_diffs))
    overall_mean_tensor_diff = float(np.mean(all_tensor_mean_abs_diffs))
    overall_max_prob_diff = float(max(all_prob_max_diffs))

    print("\n" + "=" * 80)
    print(" SUMMARY METRICS")
    print("=" * 80)
    print(f"number of samples with matching tensors:     {samples_matching_tensors} / {total_samples}")
    print(f"number with mismatching tensors:             {samples_mismatching_tensors} / {total_samples}")
    print(f"maximum tensor absolute difference:          {overall_max_tensor_diff:.8e}")
    print(f"mean tensor absolute difference:             {overall_mean_tensor_diff:.8e}")
    print(f"number with matching predictions:            {samples_matching_predictions} / {total_samples}")
    print(f"maximum probability difference:              {overall_max_prob_diff:.8e}")
    print("=" * 80)

    # -------------------------------------------------------------
    # Conclusion
    # -------------------------------------------------------------
    print("\nCONCLUSION:")
    if (
        samples_matching_tensors == total_samples
        and samples_matching_predictions == total_samples
        and overall_max_tensor_diff < 1e-5
        and overall_max_prob_diff < 1e-5
    ):
        conclusion = "PREPROCESSING CONSISTENT"
        explanation = (
            "Original evaluation and API CSV preprocessing produce numerically equivalent tensors "
            "and identical model predictions/probabilities across all 11 classes."
        )
    elif samples_matching_tensors == total_samples and samples_matching_predictions < total_samples:
        conclusion = "INFERENCE DIFFERENCE"
        explanation = "Tensors match between paths, but model predictions or probability outputs differ."
    else:
        conclusion = "PREPROCESSING MISMATCH"
        explanation = "Tensors differ materially between the original evaluation path and API CSV path."

    print(f'"{conclusion}"')
    print(f"Reason: {explanation}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_comparison()
