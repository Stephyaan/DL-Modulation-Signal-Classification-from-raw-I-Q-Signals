# AI-Based Modulation Signal Classification - Setup Guide

## Project Overview

This is a full-stack application for classifying radio signal modulation types (BPSK, QPSK, 8PSK, BFSK, CPFSK, PAM4, 16QAM, 64QAM, GFSK, AM-SSB-SC, AM-DSB-WC) using a PyTorch CNN trained on synthetic modulation data.

### Architecture

- **Frontend**: Next.js 16 with React, Tailwind CSS, and Recharts
- **Backend**: Python FastAPI with PyTorch CNN
- **ML Framework**: PyTorch 2.1.1
- **Dataset**: Synthetic modulation signals generated on-the-fly

## Quick Start

### 1. Install Frontend Dependencies

```bash
cd /vercel/share/v0-project
pnpm install
```

### 2. Install Python Backend Dependencies

```bash
cd backend
pip install -r requirements.txt
# or
pip3 install -r requirements.txt
```

### 3. Train the Model

The model needs to be trained before predictions can be made. Run the training script:

```bash
cd backend
python train.py
# or
python3 train.py
```

**Note**: First run will generate synthetic dataset (~150 samples per class). Training typically takes:
- CPU: 3-5 minutes
- GPU: 30-60 seconds

This will create:
- `models/best_model.pt` - Trained model weights
- `metrics.json` - Training history, confusion matrix, ROC curves

### 4. Start the Python Backend

In a new terminal:

```bash
cd backend
uvicorn main.py --host 0.0.0.0 --port 8000 --reload
```

Backend will be available at `http://localhost:8000`

### 5. Start the Next.js Frontend

In another terminal:

```bash
cd /vercel/share/v0-project
pnpm dev
```

Frontend will be available at `http://localhost:3000`

## File Structure

```
/vercel/share/v0-project
├── app/
│   ├── page.tsx                 # Main dashboard
│   ├── api/
│   │   ├── predict/route.ts     # Signal prediction API
│   │   ├── training-metrics/    # Metrics API
│   │   └── model-info/          # Model info API
│   └── layout.tsx               # App layout
│
├── components/
│   ├── FileUpload.tsx           # File upload UI
│   ├── PredictionCard.tsx       # Prediction results
│   ├── ConfusionMatrix.tsx      # Confusion matrix heatmap
│   ├── RocCurves.tsx            # ROC curve visualizations
│   └── TrainingMetrics.tsx      # Training history graphs
│
├── backend/
│   ├── main.py                  # FastAPI server
│   ├── train.py                 # Training script
│   ├── requirements.txt         # Python dependencies
│   │
│   ├── models/
│   │   ├── cnn_classifier.py   # PyTorch CNN models
│   │   └── best_model.pt       # Trained model (generated)
│   │
│   └── data/
│       ├── preprocessor.py      # Signal preprocessing
│       ├── generator.py         # Synthetic modulation generator
│       └── metrics.json         # Training metrics (generated)
│
├── public/
│   └── data/                    # Static data (metrics, etc)
│
└── package.json
```

## Usage

### 1. Upload a Signal File

Supported formats:
- **CSV**: Text file with I and Q columns (comma-separated)
  ```
  0.1,0.2
  0.15,0.25
  ...
  ```

- **NPY**: NumPy binary format with shape (N, 2)
  ```python
  import numpy as np
  iq_samples = np.random.randn(1000, 2)  # 1000 samples, I and Q
  np.save('signal.npy', iq_samples)
  ```

- **WAV**: Audio file (will be converted to IQ components via Hilbert transform)

### 2. View Predictions

The interface shows:
- **Detected Modulation**: Predicted modulation type
- **Confidence**: Probability score (0-100%)
- **SNR Estimate**: Estimated signal-to-noise ratio
- **Class Probabilities**: Bar chart of all 11 modulation types
- **Top 5 Predictions**: Ranking of most likely classes

### 3. View Training Analytics

Click the "Training Analytics" tab to see:
- **Training History**: Loss and accuracy curves
- **Confusion Matrix**: 11×11 heatmap of predictions vs actual
- **ROC Curves**: One-vs-rest receiver operating characteristic curves
- **Class Metrics**: Precision, recall, F1-score per modulation type

## Modulation Classes

| Class | Description |
|-------|-------------|
| BPSK | Binary Phase Shift Keying |
| QPSK | Quadrature Phase Shift Keying |
| 8PSK | 8-level Phase Shift Keying |
| BFSK | Binary Frequency Shift Keying |
| CPFSK | Continuous Phase FSK |
| PAM4 | 4-level Pulse Amplitude Modulation |
| 16QAM | 16-level Quadrature Amplitude Modulation |
| 64QAM | 64-level Quadrature Amplitude Modulation |
| GFSK | Gaussian Frequency Shift Keying |
| AM-SSB-SC | AM Single-Sideband Suppressed Carrier |
| AM-DSB-WC | AM Double-Sideband With Carrier |

## Model Architecture

**ModulationCNN (1D CNN)**
- Input: IQ samples (128 samples, 2 channels)
- 4 convolutional blocks:
  - Conv1d (2 → 32 channels)
  - Conv1d (32 → 64 channels)
  - Conv1d (64 → 128 channels)
  - Conv1d (128 → 256 channels)
- Global average pooling
- 2 fully connected layers (256 → 128 → 11)
- Batch normalization and dropout for regularization

**Training Parameters**
- Optimizer: Adam (lr=0.001)
- Loss: CrossEntropyLoss
- Batch size: 32
- Epochs: 30-50 (with early stopping)
- SNR range: -20 to +30 dB

## Environment Variables

### Backend (.env)
```
BACKEND_URL=http://localhost:8000
```

### Frontend (.env.local)
```
NEXT_PUBLIC_API_URL=http://localhost:3000/api
```

## Troubleshooting

### "Backend connection error"
- Ensure Python backend is running: `uvicorn backend/main.py --host 0.0.0.0 --port 8000`
- Check `BACKEND_URL` environment variable matches backend address

### "Model not found"
- Run training script: `python backend/train.py`
- Model weights will be saved to `backend/models/best_model.pt`

### "Metrics not available"
- Training script generates metrics automatically
- After training, analytics will be available in the UI

### Slow predictions on CPU
- Training and inference on CPU is slower. Consider:
  - Using GPU if available
  - Using pre-computed model (coming soon)
  - Reducing batch size

## API Endpoints

### POST /api/predict
Upload signal file for prediction.

**Request**:
```
Content-Type: multipart/form-data
file: (CSV, NPY, or WAV file)
```

**Response**:
```json
{
  "modulation": "QPSK",
  "confidence": 0.987,
  "probabilities": {
    "BPSK": 0.005,
    "QPSK": 0.987,
    "8PSK": 0.004,
    ...
  },
  "snr_estimate": -5.2,
  "num_windows": 3,
  "error": null
}
```

### GET /api/training-metrics
Get training history and metrics.

**Response**:
```json
{
  "history": {
    "train_loss": [...],
    "train_acc": [...],
    "val_loss": [...],
    "val_acc": [...]
  },
  "confusion_matrix": [...],
  "roc_curves": [...],
  "test_accuracy": 0.92,
  "class_names": ["BPSK", "QPSK", ...]
}
```

### GET /api/model-info
Get model metadata.

## Deployment

### Frontend (Vercel)
```bash
vercel deploy
```

### Backend (Vercel Functions or separate service)
The Python backend can be:
1. **Deployed as a separate FastAPI service** (Heroku, Railway, Render)
2. **Used in development** with local `uvicorn` server

## Performance Tips

1. **Use NPY format** for faster file upload (binary vs text)
2. **Batch predictions** using `/api/batch-predict` endpoint
3. **Pre-compute metrics** during training to avoid runtime computation
4. **Cache predictions** using SWR on frontend

## Future Improvements

- [ ] Real RadioML 2016.10A dataset support
- [ ] Transfer learning from pre-trained models
- [ ] Real-time signal classification from hardware
- [ ] Multi-class confidence intervals
- [ ] Model quantization for edge deployment
- [ ] REST API documentation (Swagger/OpenAPI)

## References

- [RadioML Datasets](https://www.deepsig.io/datasets)
- [PyTorch CNN Tutorial](https://pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Signal Processing with Python](https://scipy.org/doc/scipy/reference/signal.html)

## License

MIT License - Feel free to use for research and educational purposes.
