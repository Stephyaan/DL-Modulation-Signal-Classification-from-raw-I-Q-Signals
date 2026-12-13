"""
Compare Test Inference Script.

Runs the trained modulation classifier (backend/models/best_model.pt) on test
signal CSV files, comparing the Expected vs. Predicted modulation classes.
Uses the identical inference pipeline as backend/main.py.
"""

# Ensure dependencies: if run using system Python where torch isn't installed,
# automatically switch to backend virtual environment.
import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent
backend_dir = root_dir / "backend"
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

# Ensure backend directory is in sys.path
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

# Support both root-level and backend-level package paths for IDE linting
try:
    from backend.config.label_config import MODULATION_CLASSES, NUM_CLASSES
    from backend.config.preprocessing_config import TARGET_LENGTH
    from backend.data.preprocessor import SignalPreprocessor, estimate_snr
    from backend.models.cnn_classifier import ModulationCNN
except ImportError:
    from config.label_config import MODULATION_CLASSES, NUM_CLASSES
    from config.preprocessing_config import TARGET_LENGTH
    from data.preprocessor import SignalPreprocessor, estimate_snr
    from models.cnn_classifier import ModulationCNN


def run_inference_on_file(filepath: Path, model, preprocessor, device):
    """Run inference on a single signal file using the exact production logic."""
    content = filepath.read_bytes()
    iq_samples, _ = preprocessor.load_iq_csv(content)
    processed_windows = preprocessor.preprocess_iq(iq_samples)
    snr_est = estimate_snr(iq_samples)

    all_probs = []
    with torch.no_grad():
        for window in processed_windows:
            window_tensor = torch.from_numpy(window).unsqueeze(0).float().to(device)
            output = model(window_tensor)
            probs = torch.softmax(output, dim=1).cpu().numpy()[0]
            all_probs.append(probs)

    avg_probs = np.mean(all_probs, axis=0)
    sorted_indices = np.argsort(avg_probs)[::-1]
    
    top1_idx = sorted_indices[0]
    top2_idx = sorted_indices[1]
    
    pred_class = MODULATION_CLASSES[top1_idx]
    confidence = float(avg_probs[top1_idx])
    
    second_class = MODULATION_CLASSES[top2_idx]
    second_conf = float(avg_probs[top2_idx])

    return {
        "predicted": pred_class,
        "confidence": confidence,
        "second_pred": second_class,
        "second_conf": second_conf,
        "snr_est": snr_est,
        "num_windows": len(processed_windows),
        "num_samples": len(iq_samples)
    }


def infer_expected_class(filename: str):
    """Infer expected class from filename."""
    fname_upper = filename.upper()
    # Normalize hyphens/underscores
    fname_norm = fname_upper.replace("-", "").replace("_", "")
    
    for cls in MODULATION_CLASSES:
        cls_norm = cls.upper().replace("-", "").replace("_", "")
        if cls_norm in fname_norm:
            return cls
    return "UNKNOWN"


def main():
    print("=" * 82)
    print(" MODULATION CLASSIFIER - TEST SAMPLES INFERENCE COMPARISON")
    print("=" * 82)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Compute device: {device}")

    # Check model
    model_path = backend_dir / "models" / "best_model.pt"
    if not model_path.exists():
        print(f"[ERROR] Model file not found at: {model_path}")
        sys.exit(1)

    print(f"[INFO] Loading model: {model_path}")
    model = ModulationCNN(num_classes=NUM_CLASSES)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    preprocessor = SignalPreprocessor(target_length=TARGET_LENGTH)

    # 1. Collect test CSV files from root
    root_test_files = sorted(list(root_dir.glob("*_test.csv")))
    
    # 2. Collect test samples from backend/test_samples
    backend_samples_dir = backend_dir / "test_samples"
    backend_sample_files = sorted(list(backend_samples_dir.glob("*.csv"))) if backend_samples_dir.exists() else []

    # Combine file suites
    suites = []
    if root_test_files:
        suites.append(("Generated Test Benchmark Files (Root)", root_test_files))
    if backend_sample_files:
        suites.append(("Exported RadioML Test Split Samples (backend/test_samples)", backend_sample_files))

    if not suites:
        print("[WARNING] No test CSV files found in root or backend/test_samples.")
        return

    for suite_name, files in suites:
        print("\n" + "=" * 82)
        print(f" SUITE: {suite_name} ({len(files)} files)")
        print("=" * 82)
        print(f"{'File':<24} {'Expected':<10} {'Predicted':<10} {'Conf %':>8} {'Status':<10} {'Top 2 Alternate':<16}")
        print("-" * 82)

        matches = 0
        total = 0

        for file in files:
            expected = infer_expected_class(file.name)
            res = run_inference_on_file(file, model, preprocessor, device)
            predicted = res["predicted"]
            confidence = res["confidence"] * 100
            
            is_match = (expected == predicted)
            if is_match:
                matches += 1
                status = "MATCH"
            else:
                status = "MISMATCH"
            
            total += 1
            alt = f"{res['second_pred']} ({res['second_conf']*100:.1f}%)"

            print(f"{file.name:<24} {expected:<10} {predicted:<10} {confidence:>7.2f}% {status:<10} {alt:<16}")

        acc = (matches / total * 100.0) if total > 0 else 0.0
        print("-" * 82)
        print(f"Results: {matches}/{total} matches ({acc:.2f}% accuracy)")

    print("\n" + "=" * 82)
    print(" [INFO] Comparison inference completed successfully.")
    print("=" * 82)


if __name__ == "__main__":
    main()
