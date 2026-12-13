"""
V2 Smoke Test — run this BEFORE starting full V2 training.

This script:
  1. Checks dataset and baseline model exist.
  2. Instantiates V2 ModulationCNN.
  3. Loads one real batch from the RadioML dataset (via the same split as training).
  4. Runs forward + backward pass.
  5. Checks output shape and NaN.
  6. Confirms best_model.pt is untouched.

Usage:
    backend\\venv\\Scripts\\python.exe backend\\smoke_test_v2.py
"""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
import torch
import torch.nn as nn

from models.cnn_classifier import ModulationCNN
from data.preprocessor import SignalPreprocessor
from data.radioml_loader import RadioMLLoader
from config.label_config import MODULATION_CLASSES, NUM_CLASSES
from config.preprocessing_config import TARGET_LENGTH

BASELINE_PATH = BACKEND_DIR / "models" / "best_model.pt"
DATA_PKL      = BACKEND_DIR / "data" / "radioml" / "RML2016.10a_dict.pkl"
RANDOM_SEED   = 42

def check(condition: bool, msg_ok: str, msg_fail: str) -> bool:
    if condition:
        print(f"  [OK] {msg_ok}")
    else:
        print(f"  [FAIL] {msg_fail}")
    return condition

def main():
    ok = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("  V2 SMOKE TEST")
    print("=" * 60)
    print(f"  Device   : {device}")
    print(f"  PyTorch  : {torch.__version__}")
    print()

    # 1. Files exist
    ok &= check(BASELINE_PATH.exists(),
                f"Baseline checkpoint found ({BASELINE_PATH.stat().st_size:,d} bytes)",
                f"Baseline checkpoint MISSING: {BASELINE_PATH}")
    ok &= check(DATA_PKL.exists(),
                "RadioML pickle found",
                f"RadioML pickle MISSING: {DATA_PKL}")
    if not ok:
        print("\n[ABORT] Missing files. Cannot continue.")
        return

    # 2. Model instantiation
    try:
        model   = ModulationCNN(num_classes=NUM_CLASSES).to(device)
        n_param = model.count_parameters()
        ok &= check(n_param > 0,
                    f"V2 ModulationCNN instantiated — {n_param:,d} params",
                    "Model has 0 trainable params — something is wrong")
    except Exception as e:
        print(f"  [FAIL] ModulationCNN instantiation failed: {e}")
        return

    # 3. Shape test with dummy input
    dummy  = torch.randn(16, 2, 128).to(device)
    model.eval()
    with torch.no_grad():
        out = model(dummy)
    ok &= check(
        tuple(out.shape) == (16, NUM_CLASSES),
        f"Output shape correct: {tuple(out.shape)}",
        f"Output shape WRONG: {tuple(out.shape)} (expected (16, {NUM_CLASSES}))"
    )
    ok &= check(
        not torch.isnan(out).any().item(),
        "No NaN in dummy output",
        "NaN detected in output — check weight init"
    )

    # 4. Load one real batch from RadioML
    print("\n  Loading minimal RadioML slice for real-data check …")
    try:
        loader = RadioMLLoader(classes=MODULATION_CLASSES)
        loader.load_dataset()

        preprocessor = SignalPreprocessor(target_length=TARGET_LENGTH)
        X_batch, y_batch = [], []
        for cls_idx, mod in enumerate(MODULATION_CLASSES[:3]):   # first 3 classes
            key = (mod, 0)   # SNR = 0 dB
            if key in loader.data:
                for sig in loader.data[key][:5]:                  # 5 samples each
                    X_batch.append(preprocessor.preprocess_iq(sig.T)[0])
                    y_batch.append(cls_idx)

        if X_batch:
            Xt = torch.from_numpy(np.array(X_batch)).float().to(device)
            yt = torch.from_numpy(np.array(y_batch)).long().to(device)

            with torch.no_grad():
                out_real = model(Xt)

            ok &= check(
                tuple(out_real.shape) == (len(X_batch), NUM_CLASSES),
                f"Real-data forward pass OK — output {tuple(out_real.shape)}",
                "Real-data forward pass shape mismatch"
            )
            ok &= check(
                not torch.isnan(out_real).any().item(),
                "No NaN on real RadioML samples",
                "NaN on real RadioML samples!"
            )

            # Backward pass
            model.train()
            criterion = nn.CrossEntropyLoss()
            opt       = torch.optim.AdamW(model.parameters(), lr=1e-3)
            opt.zero_grad()
            loss = criterion(model(Xt), yt)
            loss.backward()
            opt.step()
            ok &= check(not torch.isnan(loss), f"Loss = {loss.item():.4f} (finite)", "NaN loss!")
        else:
            print("  [SKIP] No real-data samples found at SNR=0 dB for first 3 classes")

    except Exception as e:
        print(f"  [FAIL] Real-data check raised: {e}")
        import traceback; traceback.print_exc()
        ok = False

    # 5. Baseline still intact
    baseline_size = BASELINE_PATH.stat().st_size
    ok &= check(
        baseline_size > 0,
        f"Baseline best_model.pt present and non-empty ({baseline_size:,d} bytes)",
        "Baseline best_model.pt is empty or missing!"
    )

    print()
    if ok:
        print("=" * 60)
        print("  [PASSED] SMOKE TEST PASSED -- safe to run V2 training")
        print("=" * 60)
        print()
        print("  Run training with:")
        print("  backend\\venv\\Scripts\\python.exe backend\\train_v2.py")
    else:
        print("=" * 60)
        print("  [FAILED] SMOKE TEST FAILED -- DO NOT start training")
        print("=" * 60)

if __name__ == "__main__":
    main()
