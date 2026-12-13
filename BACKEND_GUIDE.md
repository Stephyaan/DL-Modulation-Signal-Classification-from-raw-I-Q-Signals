# Backend Setup Guide

## Overview

The modulation classifier backend is a Python FastAPI application that provides real-time signal classification using a PyTorch CNN model. The system supports three input formats (CSV, NPY, WAV) and outputs detailed predictions with confidence scores and class probabilities.

## Quick Start (3 Steps)

### Step 1: Install Dependencies

```bash
cd backend
pip install -r requirements.txt
```

If you encounter permission issues, use:
```bash
pip install --user -r requirements.txt
# or with pip3
pip3 install -r requirements.txt
```

### Step 2: Train the Model

The first time you run the system, you need to train the CNN model. This generates the model weights and training metrics.

```bash
python train.py
```

**Expected Output:**
```
Training Modulation Classifier CNN...
Epoch 1/20: 100%|██████████| 150/150 [00:05<00:00, 27.15it/s]
Loss: 2.4531, Acc: 0.0933 | Val Loss: 2.2891, Val Acc: 0.1467
...
Model saved to: backend/models/best_model.pt
Training metrics saved to: backend/metrics.json
✓ Training complete!
```

**Training Time:**
- CPU (laptop): 3-5 minutes
- GPU: 30-60 seconds
- No GPU? Training still works on CPU, just slower

**What Gets Created:**
- `backend/models/best_model.pt` - Trained model weights (~2 MB)
- `backend/metrics.json` - Training history, confusion matrix, ROC curves

### Step 3: Start the Server

```bash
uvicorn main:app --reload
```

Or with more control:
```bash
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

**Expected Output:**
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete
```

The server is now running and ready to accept predictions!

## Frontend Connection

Once the backend is running, the frontend automatically detects it:
1. If backend is available → Uses real predictions
2. If backend is unavailable → Falls back to demo mode with simulated predictions

**Frontend URL:** http://localhost:3000

## API Endpoints

### 1. Predict Modulation Type

**Endpoint:** `POST /api/predict`

**Input:** Signal file (CSV, NPY, or WAV)

**Response:**
```json
{
  "modulation": "QPSK",
  "confidence": 92,
  "probabilities": {
    "BPSK": 0.05,
    "QPSK": 0.92,
    "8PSK": 0.02,
    ...
  },
  "snr_estimate": 15.23,
  "num_windows": 8,
  "error": null
}
```

### 2. Get Training Metrics

**Endpoint:** `GET /api/training-metrics`

**Response:**
```json
{
  "history": {
    "train_loss": [2.45, 2.31, 2.15, ...],
    "train_acc": [0.09, 0.14, 0.25, ...],
    "val_loss": [2.29, 2.10, 1.95, ...],
    "val_acc": [0.15, 0.28, 0.42, ...]
  },
  "confusion_matrix": [[...], [...], ...],
  "classification_report": {...},
  "roc_curves": [{...}, {...}, ...],
  "test_accuracy": 0.65,
  "class_names": ["BPSK", "QPSK", ...]
}
```

### 3. Get Model Info

**Endpoint:** `GET /api/model-info`

**Response:**
```json
{
  "model_name": "ModulationCNN",
  "input_shape": [128, 2],
  "num_classes": 11,
  "class_names": ["BPSK", "QPSK", "8PSK", ...],
  "parameters": 401459
}
```

### 4. Health Check

**Endpoint:** `GET /health`

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": "2026-07-05T14:30:00"
}
```

## Input File Formats

### CSV Format

Two-column CSV with I (in-phase) and Q (quadrature) samples:

```csv
I,Q
0.1,0.05
-0.15,0.12
0.08,-0.1
...
```

**Requirements:**
- Header row required
- Minimum 128 samples
- Values in range [-1, 1] (will be normalized if needed)

### NPY Format

NumPy binary array with shape (N, 2) where N is the number of samples:

```python
import numpy as np

# Create sample IQ data
iq_data = np.random.randn(256, 2)  # 256 samples, 2 channels (I,Q)

# Save to file
np.save('signal.npy', iq_data)
```

**Requirements:**
- Shape must be (N, 2)
- Minimum 128 samples
- Float values

### WAV Format

Standard audio files (mono or stereo):

```bash
# Record audio
ffmpeg -f alsa -i default -t 1 signal.wav

# Or use any audio tool to create WAV files
```

**Requirements:**
- 16-bit or 32-bit PCM
- Any sample rate (resampled internally if needed)
- Mono or stereo

## Testing the Backend

### Using curl

```bash
# Test with CSV file
curl -X POST \
  -F "file=@signal.csv" \
  http://localhost:8000/api/predict

# Get metrics
curl http://localhost:8000/api/training-metrics

# Health check
curl http://localhost:8000/health
```

### Using Python

```python
import requests

# Test prediction
with open('signal.csv', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/api/predict',
        files={'file': f}
    )
    result = response.json()
    print(f"Modulation: {result['modulation']}")
    print(f"Confidence: {result['confidence']}%")
```

### Using the Web Interface

1. Start frontend: `pnpm dev` (in project root)
2. Navigate to http://localhost:3000
3. Click upload area or drag-drop a signal file
4. View predictions instantly

## Troubleshooting

### "ModuleNotFoundError: No module named 'torch'"

**Solution:** Install dependencies
```bash
cd backend
pip install -r requirements.txt
```

### "No such file or directory: 'models/best_model.pt'"

**Solution:** Train the model first
```bash
python train.py
```

### "Address already in use" on port 8000

**Solution:** Kill the existing process or use a different port
```bash
# Find and kill the process
lsof -i :8000
kill -9 <PID>

# Or use a different port
uvicorn main:app --port 8001 --reload
```

### Slow predictions (>5 seconds)

**Solution:** You're likely using CPU. Check if GPU is available:
```python
import torch
print(torch.cuda.is_available())  # Should be True if GPU available
```

If False, predictions will be slower on CPU but still work.

### "Backend connection error" in frontend

**Solution:** Make sure backend is running
```bash
# Terminal 1 (Backend)
cd backend && uvicorn main:app --reload

# Terminal 2 (Frontend)
pnpm dev
```

Both servers must be running for real predictions. If backend is down, frontend falls back to demo mode.

## Performance Tips

1. **Use GPU**: If available, predictions are 5-10x faster
2. **Batch Predictions**: Process multiple files in parallel
3. **Cache Model**: Model is cached in memory after first load
4. **Optimize Window Size**: Currently 128 samples per window. Larger windows = slower but potentially more accurate

## File Structure

```
backend/
├── main.py                    # FastAPI server
├── train.py                   # Training script
├── demo.py                    # Quick demo script
├── requirements.txt           # Python dependencies
├── models/
│   ├── cnn_classifier.py     # PyTorch model definition
│   └── best_model.pt         # Trained weights (generated)
├── data/
│   ├── preprocessor.py       # Signal preprocessing
│   └── generator.py          # Synthetic data generation
└── metrics.json              # Training metrics (generated)
```

## Model Architecture

The CNN is designed for signal classification with:
- **Input:** (batch_size, 2, 128) - IQ samples windowed at 128 samples
- **Architecture:**
  - Conv1D layers with ReLU and Batch Norm
  - Dropout for regularization
  - Global Average Pooling
  - Dense layers for classification
- **Output:** (batch_size, 11) - 11 modulation classes
- **Parameters:** ~400,000 trainable weights

## Training Configuration

When you run `python train.py`:

- **Dataset:** Synthetically generated IQ samples
  - 1,650 training samples (150 per class × 11 classes)
  - 330 validation samples
  - 330 test samples
- **SNR Range:** -20 to +30 dB (realistic signal conditions)
- **Modulation Types:** 11 classes
- **Epochs:** 20 with early stopping
- **Batch Size:** 32
- **Learning Rate:** 0.001 with decay
- **Optimizer:** Adam

## Environment Variables

Optional environment variables you can set:

```bash
# Backend configuration
export BACKEND_HOST=0.0.0.0
export BACKEND_PORT=8000
export LOG_LEVEL=INFO

# Data configuration
export WINDOW_SIZE=128
export SNR_MIN=-20
export SNR_MAX=30

# Frontend configuration (in frontend/.env.local)
export BACKEND_URL=http://localhost:8000
```

## Deployment

### Docker

Create a `Dockerfile` in the `backend` directory:

```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:
```bash
docker build -t modulation-classifier .
docker run -p 8000:8000 modulation-classifier
```

### Cloud Platforms

**AWS Lambda:** Package with `serverless-python-requirements` plugin
**Google Cloud Run:** Use the Dockerfile above
**Heroku:** Add Procfile: `web: uvicorn main:app --host 0.0.0.0 --port $PORT`

## Next Steps

1. **Train the model:** `python train.py`
2. **Start the backend:** `uvicorn main:app --reload`
3. **Run the frontend:** `pnpm dev` (from project root)
4. **Upload test signals:** Use the web interface at http://localhost:3000
5. **Integrate with your application:** Use the API endpoints

## Additional Resources

- [PyTorch Documentation](https://pytorch.org/docs/)
- [FastAPI Guide](https://fastapi.tiangolo.com/)
- [RadioML Dataset](https://www.deepsig.io/datasets)
- [Signal Processing with Python](https://scipy-lectures.org/)
