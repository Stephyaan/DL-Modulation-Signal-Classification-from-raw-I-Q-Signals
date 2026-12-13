"""
Quick demo script to test the modulation classifier.
Generates sample signals and makes predictions.
"""

import sys
from pathlib import Path
import numpy as np
import torch

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

from models.cnn_classifier import ModulationCNN
from data.preprocessor import SignalPreprocessor, estimate_snr
from data.generator import ModulationGenerator


def main():
    print("[INFO] Modulation Classifier Demo\n")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}\n")
    
    # Initialize components
    print("[INFO] Initializing model...")
    model = ModulationCNN(num_classes=11)
    
    # Try to load trained weights
    model_path = Path(__file__).parent / 'models' / 'best_model.pt'
    if model_path.exists():
        try:
            model.load_state_dict(torch.load(model_path, map_location=device))
            print(f"[INFO] Loaded trained model from {model_path}\n")
        except Exception as e:
            print(f"[WARNING] Could not load model: {e}")
            print("[INFO] Using untrained model for demo\n")
    else:
        print("[WARNING] No trained model found")
        print("[INFO] Run 'python train.py' first\n")
    
    model = model.to(device)
    model.eval()
    
    preprocessor = SignalPreprocessor(target_length=128)
    generator = ModulationGenerator(seed=42)
    
    # Generate sample signals
    print("[INFO] Generating sample signals...")
    class_names = generator.CLASSES
    
    for class_idx, class_name in enumerate(class_names[:3]):  # Demo first 3 classes
        print(f"\n--- {class_name} ---")
        
        # Generate signal
        generator_func = getattr(generator, class_name.lower().replace('-', '_'))
        signal = generator_func(num_samples=128, snr_db=5)
        
        # Preprocess
        processed = preprocessor.preprocess_iq(signal)
        snr = estimate_snr(signal)
        
        print(f"Signal shape: {signal.shape}, SNR: {snr:.2f} dB")
        print(f"Processed shape: {processed.shape}")
        
        # Predict
        with torch.no_grad():
            all_probs = []
            for window in processed:
                window_tensor = torch.from_numpy(window).unsqueeze(0).float().to(device)
                output = model(window_tensor)
                probs = torch.softmax(output, dim=1).cpu().numpy()[0]
                all_probs.append(probs)
            
            avg_probs = np.mean(all_probs, axis=0)
            pred_idx = np.argmax(avg_probs)
            pred_class = class_names[pred_idx]
            confidence = avg_probs[pred_idx]
        
        print(f"Predicted: {pred_class} (confidence: {confidence:.4f})")
        
        # Top 3 predictions
        top_3_idx = np.argsort(avg_probs)[::-1][:3]
        print("Top 3 predictions:")
        for i, idx in enumerate(top_3_idx):
            print(f"  {i+1}. {class_names[idx]}: {avg_probs[idx]:.4f}")
    
    print("\n[INFO] Demo completed!")
    print("[INFO] Next steps:")
    print("  1. Run 'python train.py' to train the model")
    print("  2. Run 'uvicorn main.py --reload' to start the backend")
    print("  3. Visit http://localhost:3000 for the web interface")


if __name__ == '__main__':
    main()
