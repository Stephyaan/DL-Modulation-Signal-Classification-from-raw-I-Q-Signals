"""
Minimal 1-epoch smoke-test training run to verify pipeline without full workload.
"""
import sys
import pathlib
import traceback
import psutil
import json

sys.path.insert(0, str(pathlib.Path(__file__).parent / "backend"))

from train import train_model

print("=" * 60)
print("SMOKE TEST: 1 epoch, 10 samples/class (using updated pipeline)")
print("=" * 60)

try:
    model, metrics = train_model(
        num_epochs=1,
        batch_size=32,
        learning_rate=0.001,
        num_samples_per_class=10,
        seed=42
    )
    
    print("\n" + "=" * 60)
    print("SMOKE TEST RESULTS")
    print("=" * 60)
    acc = metrics.get('test_accuracy', 0.0)
    print(f"[OK] Training finished clean.")
    print(f"[OK] Test Accuracy: {acc:.4f}")
    
    # Check artifacts
    model_path = pathlib.Path("backend/models/best_model.pt")
    metrics_path = pathlib.Path("backend/metrics.json")
    
    if model_path.exists():
        print(f"[OK] Model saved correctly at {model_path} ({model_path.stat().st_size // 1024} KB)")
    else:
        print(f"[FAIL] best_model.pt was not saved!")
        sys.exit(1)
        
    if metrics_path.exists():
        with open(metrics_path, 'r') as f:
            j = json.load(f)
        print(f"[OK] metrics.json saved correctly. Contains keys: {list(j.keys())}")
    else:
        print(f"[FAIL] metrics.json was not saved!")
        sys.exit(1)

    print("\nAll pipeline output gates PASSED.")
    sys.exit(0)

except Exception as e:
    print(f"\n[FAIL] Smoke test crashed: {e}")
    traceback.print_exc()
    sys.exit(1)
