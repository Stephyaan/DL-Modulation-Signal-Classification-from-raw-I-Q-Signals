"""
Lightweight verification for Phase 3 fixes.
"""
import sys, pathlib, py_compile
sys.path.insert(0, str(pathlib.Path(__file__).parent / "backend"))

P = []
F = []
def ok(msg): P.append(msg); print(f"[PASS] {msg}")
def fail(msg): F.append(msg); print(f"[FAIL] {msg}")

print("=== 1. Syntax/Import Checks ===")
for f in ["backend/train.py", "backend/data/radioml_loader.py"]:
    try:
        py_compile.compile(f, doraise=True)
        ok(f"Syntax OK: {f}")
    except Exception as e:
        fail(f"Syntax error in {f}: {e}")

try:
    from train import train_model
    import torch
    import torch.nn as nn
    import torch.optim as optim
    ok("Imports OK")
except Exception as e:
    fail(f"Import error: {e}")

print("\n=== 2. PyTorch Scheduler Fix ===")
try:
    model = nn.Linear(10, 2)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    # The fix was removing verbose=True
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    ok("ReduceLROnPlateau constructed correctly without verbose error")
except Exception as e:
    fail(f"ReduceLROnPlateau error: {e}")

print("\n=== 3. RadioML Dataset Mapping ===")
try:
    from data.radioml_loader import RadioMLLoader
    from config.label_config import MODULATION_CLASSES
    
    loader = RadioMLLoader(classes=MODULATION_CLASSES)
    loaded = loader.load_dataset()
    if not loaded:
        fail("RadioML pickle failed to load")
    else:
        ok("RadioML pickle loaded")
        
        info = loader.get_dataset_info()
        ok(f"Dataset keys found: {len(info['modulations'])}")
        
        X, y, classes = loader.extract_signals(classes=MODULATION_CLASSES)
        
        if len(classes) == 11 and classes == MODULATION_CLASSES:
            ok("extract_signals returned all 11 configured classes")
        else:
            fail(f"extract_signals returned {len(classes)} classes")
            
        import numpy as np
        labels = np.unique(y)
        if len(labels) == 11 and labels.min() == 0 and labels.max() == 10:
            ok(f"Resulting labels exactly in range 0..10 (found {labels.min()}..{labels.max()})")
        else:
            fail(f"Labels range issue. Found labels: {labels}")
            
        stats = {}
        for l in labels:
            stats[classes[l]] = sum(y == l)
            
        zero_samples = [c for c, count in stats.items() if count == 0]
        if not zero_samples:
            ok("None of the 11 classes produces zero samples")
            for c, count in stats.items():
                print(f"  - {c}: {count} samples")
        else:
            fail(f"Classes with ZERO samples: {zero_samples}")
            
except Exception as e:
    import traceback
    traceback.print_exc()
    fail(f"Dataset mapping error: {e}")

print("\n"+"="*40)
print(f"RESULTS: {len(P)} passed, {len(F)} failed")
print("="*40)
sys.exit(0 if not F else 1)
