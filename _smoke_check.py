"""
Phase 3 smoke-test verification script.
Checks imports, dataset, label alignment, model forward pass, and preprocessor.
Does NOT run full training.
"""
import sys
import pathlib

# ---------------------------------------------------------------------------
# 0. Path setup
# ---------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT / "backend"))

P = []; F = []

def ok(msg):   P.append(msg); print(f"[PASS] {msg}")
def fail(msg): F.append(msg); print(f"[FAIL] {msg}")
def section(title): print(f"\n{'='*60}\n {title}\n{'='*60}")

# ---------------------------------------------------------------------------
# 1. Imports
# ---------------------------------------------------------------------------
section("1. Module Imports")
try:
    import torch
    ok(f"torch {torch.__version__}")
except Exception as e:
    fail(f"torch import: {e}")

try:
    import numpy as np
    ok(f"numpy {np.__version__}")
except Exception as e:
    fail(f"numpy import: {e}")

try:
    import sklearn
    ok(f"scikit-learn {sklearn.__version__}")
except Exception as e:
    fail(f"scikit-learn import: {e}")

try:
    import scipy
    ok(f"scipy {scipy.__version__}")
except Exception as e:
    fail(f"scipy import: {e}")

try:
    import librosa
    ok(f"librosa {librosa.__version__}")
except Exception as e:
    fail(f"librosa import: {e}")

try:
    from config.label_config import MODULATION_CLASSES, NUM_CLASSES, LABEL_TO_IDX, IDX_TO_LABEL
    ok(f"config.label_config — {NUM_CLASSES} classes")
except Exception as e:
    fail(f"config.label_config: {e}")

try:
    from config.preprocessing_config import TARGET_LENGTH, WINDOW_OVERLAP
    ok(f"config.preprocessing_config — TARGET_LENGTH={TARGET_LENGTH}, WINDOW_OVERLAP={WINDOW_OVERLAP}")
except Exception as e:
    fail(f"config.preprocessing_config: {e}")

try:
    from models.cnn_classifier import ModulationCNN
    ok("models.cnn_classifier — ModulationCNN imported")
except Exception as e:
    fail(f"models.cnn_classifier: {e}")

try:
    from data.preprocessor import SignalPreprocessor, estimate_snr
    ok("data.preprocessor — SignalPreprocessor imported")
except Exception as e:
    fail(f"data.preprocessor: {e}")

try:
    from data.radioml_loader import RadioMLLoader, create_synthetic_radioml_dataset
    ok("data.radioml_loader — RadioMLLoader imported")
except Exception as e:
    fail(f"data.radioml_loader: {e}")

# ---------------------------------------------------------------------------
# 2. Dataset
# ---------------------------------------------------------------------------
section("2. RadioML Dataset")
pkl = ROOT / "backend" / "data" / "radioml" / "RML2016.10a_dict.pkl"
if not pkl.exists():
    fail(f"Dataset file not found: {pkl}")
else:
    ok(f"Dataset file exists ({pkl.stat().st_size // (1024*1024)} MB)")
    try:
        import pickle
        with open(pkl, "rb") as f:
            data = pickle.load(f, encoding="latin1")
        all_keys = list(data.keys())
        mods = sorted(set(m for m, _ in all_keys))
        snrs = sorted(set(s for _, s in all_keys))
        ok(f"Dataset opened — {len(all_keys)} (mod, snr) combinations")
        ok(f"Modulations in dataset: {mods}")
        ok(f"SNR range: {snrs[0]} dB to {snrs[-1]} dB ({len(snrs)} levels)")

        # ---------------------------------------------------------------------------
        # 3. Label alignment
        # ---------------------------------------------------------------------------
        section("3. Label Alignment")
        missing = [c for c in MODULATION_CLASSES if c not in mods]
        extra   = [c for c in mods if c not in MODULATION_CLASSES]
        if not missing:
            ok(f"All {NUM_CLASSES} MODULATION_CLASSES found in dataset")
        else:
            fail(f"Classes in config but NOT in dataset: {missing}")
        if not extra:
            ok("No extra classes in dataset outside config")
        else:
            ok(f"Extra classes in dataset (will be ignored): {extra}")

        # One sample shape check
        sample_key = (MODULATION_CLASSES[0], snrs[0])
        sample = data[sample_key][0]
        ok(f"Sample shape for {sample_key}: {sample.shape}  (expect (2, 128))")
        if sample.shape == (2, 128):
            ok("Sample shape (2, 128) confirmed — matches expected RadioML format")
        else:
            fail(f"Unexpected sample shape: {sample.shape}")

        # ---------------------------------------------------------------------------
        # 4. Preprocessor on real sample
        # ---------------------------------------------------------------------------
        section("4. Preprocessor on Real RadioML Sample")
        try:
            iq = sample.T   # (128, 2)
            preprocessor = SignalPreprocessor(target_length=TARGET_LENGTH)
            windows = preprocessor.preprocess_iq(iq)
            ok(f"preprocess_iq output shape: {windows.shape}  (expect (N, 2, 128))")
            if windows.ndim == 3 and windows.shape[1] == 2 and windows.shape[2] == TARGET_LENGTH:
                ok("Window shape correct: (N, 2, 128)")
            else:
                fail(f"Unexpected window shape: {windows.shape}")
            snr_est = estimate_snr(iq)
            ok(f"estimate_snr returned: {snr_est:.2f} dB")
        except Exception as e:
            fail(f"Preprocessor error: {e}")

    except Exception as e:
        fail(f"Dataset load error: {e}")

# ---------------------------------------------------------------------------
# 5. Model forward pass
# ---------------------------------------------------------------------------
section("5. CNN Model Forward Pass")
try:
    import torch
    model = ModulationCNN(num_classes=NUM_CLASSES)
    ok(f"ModulationCNN(num_classes={NUM_CLASSES}) initialized")

    # Dummy batch: (1, 2, 128)
    dummy = torch.randn(1, 2, TARGET_LENGTH)
    model.eval()
    with torch.no_grad():
        out = model(dummy)
    ok(f"Forward pass output shape: {out.shape}  (expect (1, {NUM_CLASSES}))")
    if out.shape == (1, NUM_CLASSES):
        ok(f"Output shape (1, {NUM_CLASSES}) confirmed — matches NUM_CLASSES")
    else:
        fail(f"Output shape mismatch: {out.shape} vs expected (1, {NUM_CLASSES})")
except Exception as e:
    fail(f"Model forward pass error: {e}")

# ---------------------------------------------------------------------------
# 6. RadioMLLoader class alignment
# ---------------------------------------------------------------------------
section("6. RadioMLLoader Class Configuration")
try:
    loader = RadioMLLoader(classes=MODULATION_CLASSES)
    ok(f"RadioMLLoader constructed with {len(loader.classes)} classes")
    if loader.classes == MODULATION_CLASSES:
        ok("loader.classes == MODULATION_CLASSES (exact match)")
    else:
        fail(f"Class mismatch: loader={loader.classes}, config={MODULATION_CLASSES}")
except Exception as e:
    fail(f"RadioMLLoader init error: {e}")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print(f"\n{'='*60}")
print(f" SUMMARY: {len(P)} passed  |  {len(F)} failed")
print(f"{'='*60}")
for m in F:
    print(f"  FAIL: {m}")
if not F:
    print("  All pipeline checks passed. Ready for smoke-test training.")

# Clean up
try:
    del data
except:
    pass

sys.exit(0 if not F else 1)
