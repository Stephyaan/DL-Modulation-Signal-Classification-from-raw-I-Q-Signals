"""
Validation script to ensure consistent predictions across multiple runs.
Tests that the same signal always produces the same prediction.
"""

import torch
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from models.cnn_classifier import ModulationCNN
from data.generator import ModulationGenerator
from data.preprocessor import SignalPreprocessor
import random


def set_seed(seed: int = 42):
    """Set global random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def validate_predictions():
    """
    Generate test signals and verify predictions are consistent across runs.
    """
    print("[INFO] Validating prediction consistency...\n")
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}\n")
    
    # Initialize model
    model = ModulationCNN(num_classes=11)
    model_path = Path(__file__).parent / 'models' / 'best_model.pt'
    
    if not model_path.exists():
        print(f"[ERROR] Model not found at {model_path}")
        print("[INFO] Please run: python train.py first")
        return
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    print(f"[INFO] Loaded model from {model_path}\n")
    
    # Initialize preprocessor and generator
    preprocessor = SignalPreprocessor(target_length=128)
    generator = ModulationGenerator()  # Will use current seed from set_seed()
    
    # Generate test signals (deterministic with fixed seed)
    test_signals = {
        'BPSK': generator.bpsk(num_samples=128, snr_db=10),
        'QPSK': generator.qpsk(num_samples=128, snr_db=10),
    }
    
    class_names = generator.CLASSES
    
    print("[INFO] Testing prediction consistency across multiple runs:\n")
    print("=" * 80)
    
    # Test each signal multiple times
    for signal_name, signal in test_signals.items():
        print(f"\n{signal_name} Signal Test:")
        print("-" * 80)
        
        predictions = []
        confidences = []
        
        # Run prediction 5 times
        for run in range(5):
            # Reset seed before each prediction to ensure consistency
            set_seed(42)
            
            # Preprocess
            processed = preprocessor.preprocess_iq(signal)
            
            # Predict
            model.eval()
            with torch.no_grad():
                all_probs = []
                for window in processed:
                    window_tensor = torch.from_numpy(window).unsqueeze(0).float().to(device)
                    output = model(window_tensor)
                    probs = torch.softmax(output, dim=1).cpu().numpy()[0]
                    all_probs.append(probs)
                
                avg_probs = np.mean(all_probs, axis=0)
                pred_idx = np.argmax(avg_probs)
                pred_name = class_names[pred_idx]
                confidence = avg_probs[pred_idx]
                
                predictions.append(pred_name)
                confidences.append(confidence)
        
        # Check consistency
        all_same = all(p == predictions[0] for p in predictions)
        
        print(f"Run 1: {predictions[0]} (confidence: {confidences[0]:.4f})")
        print(f"Run 2: {predictions[1]} (confidence: {confidences[1]:.4f})")
        print(f"Run 3: {predictions[2]} (confidence: {confidences[2]:.4f})")
        print(f"Run 4: {predictions[3]} (confidence: {confidences[3]:.4f})")
        print(f"Run 5: {predictions[4]} (confidence: {confidences[4]:.4f})")
        
        if all_same:
            print(f"✓ PASSED: All predictions are consistent = {predictions[0]}")
        else:
            print(f"✗ FAILED: Predictions are inconsistent: {set(predictions)}")
        
        print("-" * 80)
    
    print("\n" + "=" * 80)
    print("[INFO] Validation complete!")


if __name__ == '__main__':
    validate_predictions()
