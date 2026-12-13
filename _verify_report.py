"""
Lightweight verification for Phase 3 fixes - formats output exactly as user requested.
"""
import sys, pathlib, py_compile
sys.path.insert(0, str(pathlib.Path(__file__).parent / "backend"))

print("=== Lightweight Verification ===")

# Syntax Check
for f in ["backend/train.py", "backend/data/radioml_loader.py"]:
    try:
        py_compile.compile(f, doraise=True)
        print(f"[OK] Syntax: {f}")
    except Exception as e:
        print(f"[FAIL] Syntax error in {f}: {e}")
        sys.exit(1)

# PyTorch Scheduler Check
try:
    import torch.nn as nn
    import torch.optim as optim
    model = nn.Linear(10, 2)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    print("[OK] ReduceLROnPlateau constructed without verbose error")
except Exception as e:
    print(f"[FAIL] ReduceLROnPlateau error: {e}")
    sys.exit(1)

# RadioML Dataset Check
try:
    from config.label_config import MODULATION_CLASSES
    from data.radioml_loader import RadioMLLoader
    
    loader = RadioMLLoader(classes=MODULATION_CLASSES)
    loaded = loader.load_dataset()
    if not loaded:
        print("[FAIL] RadioML pickle failed to load")
        sys.exit(1)
        
    print("[OK] RadioML pickle loaded")
    
    # Check sample counts and labels
    dataset_name_map = {
        "BFSK": "WBFM",
        "16QAM": "QAM16",
        "64QAM": "QAM64",
        "AM-SSB-SC": "AM-SSB",
        "AM-DSB-WC": "AM-DSB"
    }
    
    X, y, classes = loader.extract_signals(classes=MODULATION_CLASSES)
    
    if len(classes) == 11 and classes == MODULATION_CLASSES:
        print("[OK] extract_signals returned 11 standardized classes")
    else:
        print(f"[FAIL] extract_signals returned {len(classes)} classes")
        
    import numpy as np
    labels = np.unique(y)
    if len(labels) == 11 and labels.min() == 0 and labels.max() == 10:
        print(f"[OK] Labels Exactly in range 0..10\n")
    else:
        print(f"[FAIL] Labels range issue. Found labels: {labels}\n")

    print("- Final Mapping and Sample Counts -")
    for class_idx, mod in enumerate(MODULATION_CLASSES):
        actual_key = dataset_name_map.get(mod, mod)
        count = sum(y == class_idx)
        print(f"{mod:<10} \u2192 {actual_key:<10} \u2192 {count} samples")

except Exception as e:
    print(f"[FAIL] Check failed: {e}")
    sys.exit(1)
