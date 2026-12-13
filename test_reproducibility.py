#!/usr/bin/env python3
"""
Quick test script to verify the reproducibility fixes.
Run this after training to confirm predictions are consistent.
"""

import sys
from pathlib import Path
import subprocess
import time

def print_header(text):
    """Print formatted header."""
    print("\n" + "="*80)
    print(f"  {text}")
    print("="*80 + "\n")

def run_command(cmd, description):
    """Run a command and report results."""
    print(f"→ {description}...")
    print(f"  Command: {cmd}\n")
    result = subprocess.run(cmd, shell=True, cwd="backend")
    print()
    return result.returncode == 0

def main():
    """Run reproducibility tests."""
    print_header("Modulation Signal Classification - Reproducibility Tests")
    
    # Check if backend exists
    backend_path = Path("backend")
    if not backend_path.exists():
        print("❌ ERROR: backend/ directory not found")
        print("   Please ensure you're in the project root directory")
        return False
    
    # Step 1: Check if model exists
    model_path = backend_path / "models" / "best_model.pt"
    print("Step 1: Checking for trained model...")
    print(f"  Looking for: {model_path}")
    
    if model_path.exists():
        print("  ✓ Model found!\n")
    else:
        print("  ❌ Model not found. Training first...\n")
        if not run_command("python train.py", "Training model"):
            print("❌ Training failed")
            return False
        print("  ✓ Training completed!\n")
    
    # Step 2: Validate consistency
    print_header("Step 2: Validating Prediction Consistency")
    print("Running validation script...")
    print("This will test the same signal 5 times to ensure consistent predictions.\n")
    
    if not run_command("python validate_consistency.py", "Consistency validation"):
        print("❌ Validation failed")
        return False
    
    # Step 3: Summary
    print_header("Test Summary")
    print("✓ Model training: OK")
    print("✓ Prediction consistency: OK")
    print("✓ All tests passed!\n")
    
    print("Next steps:")
    print("  1. Start the backend: cd backend && python main.py")
    print("  2. Upload signal files through the frontend")
    print("  3. Verify same signal always returns same prediction\n")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
