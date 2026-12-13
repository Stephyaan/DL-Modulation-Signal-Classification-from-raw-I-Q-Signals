"""Print exact modulation class names from the RadioML pickle."""
import sys, pickle, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent / "backend"))
from config.label_config import MODULATION_CLASSES

pkl = pathlib.Path("backend/data/radioml/RML2016.10a_dict.pkl")
with open(pkl, "rb") as f:
    data = pickle.load(f, encoding="latin1")

dataset_mods = sorted(set(m for m, _ in data.keys()))
print("=== Dataset modulation names ===")
for m in dataset_mods:
    print(repr(m))

print("\n=== Config MODULATION_CLASSES ===")
for m in MODULATION_CLASSES:
    print(repr(m))

print("\n=== Comparison ===")
missing = [c for c in MODULATION_CLASSES if c not in dataset_mods]
extra   = [c for c in dataset_mods if c not in MODULATION_CLASSES]
print(f"In config but NOT in dataset: {missing}")
print(f"In dataset but NOT in config: {extra}")
