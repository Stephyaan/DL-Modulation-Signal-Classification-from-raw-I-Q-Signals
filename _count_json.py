"""Write sample counts to JSON for clean reading."""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).parent / "backend"))
from config.label_config import MODULATION_CLASSES
from data.radioml_loader import RadioMLLoader

loader = RadioMLLoader(classes=MODULATION_CLASSES)
loader.load_dataset()

counts = {}
for mod in MODULATION_CLASSES:
    n = 0
    for snr in loader.snrs:
        if (mod, snr) in loader.data:
            n += len(loader.data[(mod, snr)])
    counts[mod] = n

with open("_counts.json", "w") as f:
    json.dump(counts, f, indent=2)
print("Written to _counts.json")
