"""
Dry-run the RadioML extraction to see how many samples each class yields.
Does NOT train — just counts samples per class.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent / "backend"))

from config.label_config import MODULATION_CLASSES, NUM_CLASSES
from data.radioml_loader import RadioMLLoader

print(f"Loading dataset for {NUM_CLASSES} classes: {MODULATION_CLASSES}\n")

loader = RadioMLLoader(classes=MODULATION_CLASSES)
if not loader.load_dataset():
    print("[FAIL] Could not load dataset")
    sys.exit(1)

print("\n=== Sample counts per class (all SNRs, no limit) ===")
total = 0
for class_idx, mod in enumerate(MODULATION_CLASSES):
    count = 0
    for snr in loader.snrs:
        key = (mod, snr)
        if key in loader.data:
            count += len(loader.data[key])
    status = "[OK] " if count > 0 else "[MISS]"
    print(f"  {status} [{class_idx:2d}] {mod:12s}: {count:6d} samples")
    total += count

print(f"\n  Total: {total} samples across all classes")
found = sum(1 for m in MODULATION_CLASSES if any((m, s) in loader.data for s in loader.snrs))
print(f"  Classes with data: {found}/{NUM_CLASSES}")
