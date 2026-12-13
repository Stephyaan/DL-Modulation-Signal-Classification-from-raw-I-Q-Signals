"""
FastAPI server for modulation signal classification.
Provides endpoints for signal upload, prediction, and analytics.
"""

import torch
import numpy as np
import json
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import sys
import random

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

# Set global random seeds for reproducibility in inference
def set_seed(seed: int = 42):
    """Set random seed for all libraries during inference."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

from models.cnn_classifier import ModulationCNN
from data.preprocessor import SignalPreprocessor, estimate_snr
from config.label_config import MODULATION_CLASSES, NUM_CLASSES, LABEL_TO_IDX, IDX_TO_LABEL
from config.preprocessing_config import TARGET_LENGTH


# Initialize FastAPI app
app = FastAPI(title="Modulation Signal Classifier", version="1.0.0")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model and preprocessor
model = None
device = None
preprocessor = None
metrics = None
# Use unified class names from config (not hardcoded)
class_names = MODULATION_CLASSES


@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    global model, device, preprocessor, metrics
    
    # Set seed for reproducible inference
    set_seed(42)
    
    print("[INFO] Loading model and metrics...")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}")
    
    # Initialize model with unified class count
    model = ModulationCNN(num_classes=NUM_CLASSES)
    
    # Try to load trained weights
    model_path = Path(__file__).parent / 'models' / 'best_model.pt'
    if model_path.exists():
        try:
            model.load_state_dict(torch.load(model_path, map_location=device))
            print(f"[INFO] Loaded model from {model_path}")
        except Exception as e:
            print(f"[WARNING] Could not load model weights: {e}")
            print("[INFO] Model will use random initialization")
    else:
        print("[WARNING] Model weights not found. Model initialized with random weights.")
        print("[INFO] Run 'python train.py' to train the model.")
    
    model = model.to(device)
    model.eval()
    
    # Initialize preprocessor with unified config
    preprocessor = SignalPreprocessor(target_length=TARGET_LENGTH)
    
    # Try to load metrics
    metrics_path = Path(__file__).parent / 'metrics.json'
    if metrics_path.exists():
        try:
            with open(metrics_path) as f:
                metrics = json.load(f)
            print(f"[INFO] Loaded metrics from {metrics_path}")
        except Exception as e:
            print(f"[WARNING] Could not load metrics: {e}")
            metrics = None
    else:
        print("[WARNING] Metrics file not found.")
        metrics = None
    
    print("[INFO] Server ready for predictions!")


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(device)
    }


@app.get("/api/model-info")
async def model_info():
    """Get model information and metadata."""
    return {
        "model_name": "ModulationCNN",
        "num_classes": NUM_CLASSES,
        "input_shape": [TARGET_LENGTH, 2],
        "input_format": "IQ samples (I-channel, Q-channel)",
        "classes": class_names,
        "label_to_idx": LABEL_TO_IDX,
        "idx_to_label": {str(k): v for k, v in IDX_TO_LABEL.items()},
        "snr_range": [-20, 30],
        "training_samples": "Synthetic or RadioML modulation signals",
        "architecture": "1D CNN with 4 convolutional blocks",
        "device": str(device)
    }


@app.get("/api/dataset-status")
async def dataset_status():
    """Check which dataset is available (RadioML or synthetic fallback)."""
    radioml_path = Path(__file__).parent / 'data' / 'radioml' / 'RML2016.10a_dict.pkl'
    
    return {
        "radioml_available": radioml_path.exists(),
        "dataset_path": str(radioml_path),
        "fallback_available": True,
        "message": "RadioML dataset found" if radioml_path.exists() else "Using synthetic fallback"
    }


@app.get("/api/training-metrics")
async def training_metrics():
    """Get training metrics, confusion matrix, and ROC curves."""
    if metrics is None:
        raise HTTPException(
            status_code=404,
            detail="Metrics not available. Run training first."
        )
    
    return metrics


class TrainingConfig(BaseModel):
    """JSON body schema for the /api/train endpoint."""
    num_epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 0.001
    num_samples_per_class: int = 150


@app.post("/api/train")
async def train(config: TrainingConfig):
    """
    Train the modulation classifier model with fixed random seed.

    Accepts a JSON body matching TrainingConfig. All fields are optional
    and fall back to the defaults above if omitted.

    IMPORTANT: Training uses seed=42 for reproducible results.
    The same training will produce the same model every time.
    """
    try:
        from train import train_model

        print("\n" + "="*80)
        print("[INFO] TRAINING WITH FIXED RANDOM SEED FOR REPRODUCIBILITY")
        print("="*80)
        print(f"[INFO] Configuration:")
        print(f"  - Random Seed: 42 (FIXED FOR REPRODUCIBILITY)")
        print(f"  - Epochs: {config.num_epochs}")
        print(f"  - Batch Size: {config.batch_size}")
        print(f"  - Learning Rate: {config.learning_rate}")
        print(f"  - Samples Per Class: {config.num_samples_per_class}")
        print("="*80 + "\n")

        # Train with fixed seed for reproducibility
        model_trained, metrics = train_model(
            num_epochs=config.num_epochs,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            num_samples_per_class=config.num_samples_per_class,
            seed=42  # CRITICAL: Fixed seed ensures reproducible training
        )

        test_acc = metrics.get('test_accuracy', 0)

        print("\n" + "="*80)
        print("[SUCCESS] TRAINING COMPLETED")
        print("="*80)
        print(f"[INFO] Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
        print(f"[INFO] Model saved with deterministic seed=42")
        print(f"[INFO] Future predictions will be REPRODUCIBLE")
        print("="*80 + "\n")

        return {
            "status": "success",
            "message": "Model training completed successfully with deterministic seed",
            "test_accuracy": float(test_acc),
            "model_saved": True,
            "seed_used": 42,
            "seed_note": "Fixed seed ensures 100% reproducible predictions",
            "metrics": metrics
        }

    except Exception as e:
        print(f"\n[ERROR] Training failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return {
            "status": "error",
            "message": str(e),
            "test_accuracy": 0,
            "model_saved": False,
            "error": str(e)
        }, 500


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predict modulation type from uploaded signal file.
    
    Supports:
    - CSV files with columns: I, Q (comma-separated)
    - NPY files (numpy binary format) with shape (N, 2)
    - WAV audio files
    
    Returns:
        {
            "modulation": "QPSK",
            "confidence": 0.98,
            "probabilities": {...},
            "snr_estimate": -5.2,
            "error": null
        }
    """
    try:
        # Read file content
        content = await file.read()
        
        if len(content) == 0:
            raise ValueError("Empty file uploaded")
        
        # Parse based on file extension
        filename = file.filename.lower()
        
        if filename.endswith('.csv'):
            iq_samples, _ = preprocessor.load_iq_csv(content)
        elif filename.endswith('.npy'):
            iq_samples, _ = preprocessor.load_iq_npy(content)
        elif filename.endswith('.wav'):
            iq_samples, _ = preprocessor.load_wav(content)
        else:
            raise ValueError(
                f"Unsupported file format: {filename}. "
                "Supported: .csv, .npy, .wav"
            )
        
        # Preprocess
        processed_signals = preprocessor.preprocess_iq(iq_samples)
        
        # Estimate SNR
        snr_estimate = estimate_snr(iq_samples)
        
        # Inference with deterministic mode
        model.eval()  # Ensure dropout is disabled
        with torch.no_grad():
            # Average predictions across windows
            all_probs = []
            
            for window in processed_signals:
                window_tensor = torch.from_numpy(window).unsqueeze(0).float().to(device)
                output = model(window_tensor)
                probs = torch.softmax(output, dim=1).cpu().numpy()[0]
                all_probs.append(probs)
            
            # Average probabilities
            avg_probs = np.mean(all_probs, axis=0)
            
            # Get prediction
            pred_class_idx = np.argmax(avg_probs)
            pred_modulation = class_names[pred_class_idx]
            confidence = float(avg_probs[pred_class_idx])
        
        # Build probability dictionary
        probabilities = {
            class_names[i]: float(avg_probs[i])
            for i in range(len(class_names))
        }
        
        return {
            "modulation": pred_modulation,
            "confidence": confidence,
            "probabilities": probabilities,
            "snr_estimate": float(snr_estimate),
            "num_windows": len(processed_signals),
            "error": None
        }
    
    except Exception as e:
        print(f"[ERROR] Prediction failed: {str(e)}")
        return JSONResponse(
            status_code=400,
            content={
                "modulation": None,
                "confidence": 0.0,
                "probabilities": {name: 0.0 for name in class_names},
                "snr_estimate": None,
                "num_windows": 0,
                "error": str(e)
            }
        )


@app.post("/api/batch-predict")
async def batch_predict(files: list = File(...)):
    """
    Predict for multiple files in batch.
    
    Returns:
        List of predictions
    """
    results = []
    
    for file in files:
        result = await predict(file)
        results.append(result)
    
    return {"predictions": results}


@app.get("/")
async def root():
    """Root endpoint with API documentation."""
    return {
        "name": "Modulation Signal Classifier API",
        "version": "1.0.0",
        "endpoints": {
            "health": "GET /health",
            "model_info": "GET /api/model-info",
            "training_metrics": "GET /api/training-metrics",
            "predict": "POST /api/predict (file upload)",
            "batch_predict": "POST /api/batch-predict (multiple files)"
        },
        "supported_formats": ["CSV", "NPY", "WAV"],
        "documentation": "/docs"
    }


if __name__ == "__main__":
    import uvicorn
    
    # Run server
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False
    )
