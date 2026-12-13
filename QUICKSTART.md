# Quick Start Guide - Modulation Signal Classifier

## ⚡ Get Running in 5 Minutes

### Terminal 1: Frontend Setup
```bash
cd /vercel/share/v0-project
pnpm install
pnpm dev
# Frontend running at http://localhost:3000
```

### Terminal 2: Backend Setup & Training
```bash
cd /vercel/share/v0-project/backend
pip install -r requirements.txt
python train.py
# Model trained and saved to models/best_model.pt
# Metrics saved to metrics.json
```

### Terminal 3: Start Backend Server
```bash
cd /vercel/share/v0-project/backend
uvicorn main.py --host 0.0.0.0 --port 8000 --reload
# API running at http://localhost:8000
```

### Visit the App
```
http://localhost:3000
```

---

## 📤 Using the App

### 1. Upload a Signal
- **Drag & drop** or **click to browse**
- Supported formats: **CSV**, **NPY**, **WAV**

### 2. Get Prediction
- Modulation type (e.g., QPSK)
- Confidence percentage (0-100%)
- SNR estimate
- All class probabilities

### 3. View Analytics** (after training)
- Training history graphs
- Confusion matrix heatmap
- ROC curves per modulation
- Per-class metrics

---

## 🧪 Create Test Signal Files

### Python Script to Generate Test Signal
```python
import numpy as np

# Create a QPSK signal
bits = np.random.randint(0, 2, 256)
i_bits = 2 * bits[:128] - 1
q_bits = 2 * bits[128:] - 1
signal = np.column_stack([i_bits / np.sqrt(2), q_bits / np.sqrt(2)])

# Save as NPY (binary)
np.save('qpsk_signal.npy', signal)

# Save as CSV (text)
np.savetxt('qpsk_signal.csv', signal, delimiter=',')
```

Then upload one of these files to the app!

---

## 🐍 Training Details

The `train.py` script will:
1. Generate 150 samples per modulation type
2. Preprocess into 128-sample windows
3. Train for 30 epochs with early stopping
4. Save best model to `models/best_model.pt`
5. Export metrics to `metrics.json`

Training time:
- **CPU**: 3-5 minutes
- **GPU**: 30-60 seconds

---

## 🔌 API Quick Reference

### Predict Signal
```bash
curl -X POST -F "file=@signal.csv" \
  http://localhost:8000/api/predict
```

### Get Model Info
```bash
curl http://localhost:8000/api/model-info
```

### Get Metrics
```bash
curl http://localhost:8000/api/training-metrics
```

### Health Check
```bash
curl http://localhost:8000/health
```

---

## 📊 Supported Modulation Types

| Class | Name |
|-------|------|
| 1 | BPSK - Binary Phase Shift Keying |
| 2 | QPSK - Quadrature Phase Shift Keying |
| 3 | 8PSK - 8-level Phase Shift Keying |
| 4 | BFSK - Binary Frequency Shift Keying |
| 5 | CPFSK - Continuous Phase FSK |
| 6 | PAM4 - 4-level Pulse Amplitude Modulation |
| 7 | 16QAM - 16-level QAM |
| 8 | 64QAM - 64-level QAM |
| 9 | GFSK - Gaussian Frequency Shift Keying |
| 10 | AM-SSB-SC - Single-Sideband Suppressed Carrier |
| 11 | AM-DSB-WC - Double-Sideband With Carrier |

---

## 🆘 Troubleshooting

### "Backend connection error"
❌ Backend not running
✅ Run `uvicorn main.py --reload` in `backend/` folder

### "Model not found"
❌ Model not trained
✅ Run `python train.py` in `backend/` folder

### "Metrics not available"
❌ Training not completed
✅ Analytics appear after `train.py` finishes

### "File format not supported"
❌ Wrong file extension
✅ Use `.csv`, `.npy`, or `.wav` files

---

## 💡 Tips & Tricks

### Faster Training
Edit `backend/train.py` line 239:
```python
num_samples_per_class=50  # Reduce for faster demo
```

### Demo Mode
```bash
cd backend
python demo.py
```
Quick test without web UI.

### Check GPU
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### Monitor Training
Watch the terminal output for loss/accuracy improvements.

---

## 🎯 Next Steps

1. ✅ Get it running locally
2. ✅ Generate/upload test signals
3. ✅ View predictions and analytics
4. 📚 Read `SETUP.md` for detailed configuration
5. 🚀 Deploy to Vercel (frontend) and cloud (backend)

---

## 📚 Full Documentation

- **`SETUP.md`** - Complete installation & configuration
- **`IMPLEMENTATION.md`** - Architecture & technical details
- **`README`** (coming) - Project overview

---

**Happy signal classifying! 🎉**
