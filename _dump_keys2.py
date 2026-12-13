"""Inspect exact RadioML keys programmatically."""
import sys, pathlib, pickle, json
sys.path.insert(0, str(pathlib.Path(__file__).parent / "backend"))

pkl = pathlib.Path("backend/data/radioml/RML2016.10a_dict.pkl")
with open(pkl, "rb") as f:
    data = pickle.load(f, encoding="latin1")

dataset_mods = sorted(set(m for m, _ in data.keys()))

with open("_keys_tmp.json", "w", encoding="utf-8") as f:
    json.dump(dataset_mods, f, indent=2)
print("Keys dumped to _keys_tmp.json")
