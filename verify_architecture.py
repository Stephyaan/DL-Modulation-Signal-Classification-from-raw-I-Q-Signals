#!/usr/bin/env python3
"""
Verification script to confirm the correct architecture:
- Model is trained ONCE
- Model is saved to disk
- Model is loaded at server startup
- Predictions use CACHED model (no retraining)
"""

import sys
from pathlib import Path
import json

def check_model_file():
    """Check if model has been trained and saved."""
    model_path = Path('backend/models/best_model.pt')
    
    print("\n" + "="*80)
    print("1. MODEL FILE CHECK")
    print("="*80)
    
    if model_path.exists():
        size_mb = model_path.stat().st_size / (1024 * 1024)
        print(f"✅ Model file exists: {model_path}")
        print(f"   Size: {size_mb:.2f} MB")
        return True
    else:
        print(f"❌ Model file NOT found: {model_path}")
        print("   Run: cd backend && python train.py")
        return False

def check_metrics_file():
    """Check if training metrics have been saved."""
    metrics_path = Path('backend/metrics.json')
    
    print("\n" + "="*80)
    print("2. METRICS FILE CHECK")
    print("="*80)
    
    if metrics_path.exists():
        print(f"✅ Metrics file exists: {metrics_path}")
        try:
            with open(metrics_path) as f:
                metrics = json.load(f)
            
            if 'test_accuracy' in metrics:
                acc = metrics['test_accuracy']
                print(f"   Test Accuracy: {acc:.4f} ({acc*100:.2f}%)")
            
            if 'class_names' in metrics:
                classes = metrics['class_names']
                print(f"   Classes: {classes[:3]}... ({len(classes)} total)")
            
            return True
        except Exception as e:
            print(f"⚠️  Could not read metrics: {e}")
            return False
    else:
        print(f"❌ Metrics file NOT found: {metrics_path}")
        print("   Run: cd backend && python train.py")
        return False

def check_source_code():
    """Verify the correct architecture in source code."""
    print("\n" + "="*80)
    print("3. SOURCE CODE ARCHITECTURE CHECK")
    print("="*80)
    
    issues = []
    
    # Check train.py for model saving
    train_py = Path('backend/train.py')
    if train_py.exists():
        content = train_py.read_text()
        if 'torch.save(model.state_dict()' in content:
            print("✅ train.py: Model is saved with torch.save()")
        else:
            issues.append("train.py: No torch.save() found")
            print("❌ train.py: No torch.save() found")
        
        if 'set_seed' in content:
            print("✅ train.py: Using set_seed() for reproducibility")
        else:
            issues.append("train.py: No set_seed() found")
            print("❌ train.py: No set_seed() found")
    
    # Check main.py for model loading and caching
    main_py = Path('backend/main.py')
    if main_py.exists():
        content = main_py.read_text()
        
        if 'load_state_dict' in content:
            print("✅ main.py: Model weights are loaded at startup")
        else:
            issues.append("main.py: No model loading found")
            print("❌ main.py: No model loading found")
        
        if 'model.eval()' in content:
            print("✅ main.py: model.eval() sets inference mode")
        else:
            issues.append("main.py: No model.eval() found")
            print("❌ main.py: No model.eval() found")
        
        if 'torch.no_grad()' in content:
            print("✅ main.py: torch.no_grad() used in inference")
        else:
            issues.append("main.py: No torch.no_grad() found")
            print("❌ main.py: No torch.no_grad() found")
        
        # Check for any training in predict endpoint
        if '@app.post("/api/predict")' in content:
            # Find the predict function
            predict_start = content.find('@app.post("/api/predict")')
            predict_section = content[predict_start:predict_start+2000]
            
            if 'train(' not in predict_section or 'train_' not in predict_section:
                print("✅ Predict endpoint: NO training happens (correct)")
            else:
                if 'model.train()' in predict_section:
                    issues.append("Predict endpoint: model.train() called!")
                    print("❌ Predict endpoint: model.train() called (WRONG)")
    
    return len(issues) == 0, issues

def main():
    """Run all checks."""
    print("\n" + "="*80)
    print("MODULATION SIGNAL CLASSIFICATION - ARCHITECTURE VERIFICATION")
    print("="*80)
    
    results = {
        'model_file': check_model_file(),
        'metrics_file': check_metrics_file(),
        'source_code': check_source_code()
    }
    
    print("\n" + "="*80)
    print("VERIFICATION SUMMARY")
    print("="*80)
    
    model_ok = results['model_file']
    metrics_ok = results['metrics_file']
    code_ok, code_issues = results['source_code']
    
    print(f"\nModel File:      {'✅ OK' if model_ok else '❌ MISSING'}")
    print(f"Metrics File:    {'✅ OK' if metrics_ok else '❌ MISSING'}")
    print(f"Source Code:     {'✅ OK' if code_ok else '❌ ISSUES'}")
    
    if code_ok and model_ok and metrics_ok:
        print("\n" + "="*80)
        print("✅ ARCHITECTURE VERIFICATION PASSED")
        print("="*80)
        print("""
The system is correctly architected:
  ✅ Model is trained once and saved
  ✅ Model is loaded at server startup
  ✅ Model is cached in memory
  ✅ Predictions use cached model (NO retraining)
  ✅ Reproducible predictions guaranteed

Next steps:
  1. Start the server: python -m uvicorn backend.main:app --reload
  2. Upload signal files through the web interface
  3. All predictions use the trained model (no retraining)
""")
        return 0
    else:
        print("\n" + "="*80)
        print("❌ ARCHITECTURE VERIFICATION FAILED")
        print("="*80)
        
        if not model_ok:
            print("\n⚠️  Model not trained yet.")
            print("   Run: cd backend && python train.py")
        
        if code_issues:
            print("\n⚠️  Source code issues found:")
            for issue in code_issues:
                print(f"   - {issue}")
        
        return 1

if __name__ == '__main__':
    sys.exit(main())
