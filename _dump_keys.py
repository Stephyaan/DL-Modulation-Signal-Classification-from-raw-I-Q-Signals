"""Dump exact dataset keys so we can compare to config — writes to a UTF-8 file."""
import sys, pickle, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).parent / "backend"))
from config.label_config import MODULATION_CLASSES

pkl = pathlib.Path("backend/data/radioml/RML2016.10a_dict.pkl")
with open(pkl, "rb") as f:
    data = pickle.load(f, encoding="latin1")

dataset_mods = sorted(set(m for m, _ in data.keys()))

result = {
    "dataset_mods": dataset_mods,
    "config_mods": MODULATION_CLASSES,
    "in_config_but_not_dataset": [c for c in MODULATION_CLASSES if c not in dataset_mods],
    "in_dataset_but_not_config": [c for c in dataset_mods if c not in MODULATION_CLASSES],
}

with open("_keys_result.json", "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)
    
print("Done — results written to _keys_result.json")
