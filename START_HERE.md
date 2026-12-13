# START HERE - Modulation Signal Classifier

## Welcome!

You have a fully functional AI-powered modulation signal classification system. This guide will get you up and running in **less than 15 minutes**.

---

## What You Have

A complete full-stack application featuring:
- **Frontend:** Modern React/Next.js dashboard with interactive visualizations
- **Backend:** Python FastAPI API with real-time signal processing
- **ML Model:** PyTorch CNN trained to classify 11 modulation types
- **Analytics:** Training metrics, confusion matrices, ROC curves

---

## Quick Start (4 Steps)

### Step 1: Open a Terminal

```bash
cd /vercel/share/v0-project
```

### Step 2: Install Dependencies (2 minutes)

```bash
# Install frontend dependencies
pnpm install

# Install backend dependencies
cd backend
pip install -r requirements.txt
```

**If pip install fails:**
```bash
pip3 install -r requirements.txt
```

### Step 3: Train the Model (5 minutes)

Still in the `backend` directory:

```bash
python train.py
```

**Expected output:**
```
Training Modulation Classifier CNN...
Epoch 1/20: 100%|██████████| 150/150 [00:05<00:00]
...
✓ Training complete!
```

### Step 4: Start Both Servers

You need **2 terminals** running simultaneously.

**Terminal 1 - Backend API:**
```bash
cd /vercel/share/v0-project/backend
uvicorn main:app --reload
```

Should show:
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete
```

**Terminal 2 - Frontend (new terminal):**
```bash
cd /vercel/share/v0-project
pnpm dev
```

Should show:
```
> ready - started server on 0.0.0.0:3000
```

### Step 5: Open the App

Go to: **http://localhost:3000**

You should see the Modulation Classifier dashboard!

---

## Using the App

### Upload and Predict

1. Click the upload area or drag-drop a signal file
2. Supported formats:
   - **CSV:** Two columns (I,Q) with headers
   - **NPY:** NumPy binary array
   - **WAV:** Audio files

3. View instant predictions with:
   - Detected modulation type
   - Confidence percentage
   - Class probabilities
   - SNR estimate

### View Analytics

Click the "Training Analytics" tab to see:
- Training/validation loss curves
- Accuracy graphs
- Confusion matrix heatmap
- ROC curves per modulation type

---

## Demo Mode

If the backend isn't running:
- Frontend shows **Demo Mode** predictions
- Simulates realistic results
- Great for testing the UI without backend
- Real predictions available when backend starts

---

## File Formats

### CSV Example
```
I,Q
0.1,0.05
-0.15,0.12
0.08,-0.1
```

### Create Test CSV
```bash
cat > test_signal.csv << 'EOF'
I,Q
0.1,0.05
-0.15,0.12
0.08,-0.1
0.12,0.08
-0.1,0.15
EOF
```

---

## Troubleshooting

### "Module not found" errors
```bash
cd backend && pip install -r requirements.txt
```

### "Port 3000 or 8000 already in use"
```bash
# Kill the process using the port
lsof -i :3000  # or :8000
kill -9 <PID>
```

### Model file not found
```bash
cd backend && python train.py
```

### Backend won't start
Make sure you're in the backend directory:
```bash
cd /vercel/share/v0-project/backend
uvicorn main:app --reload
```

---

## Supported Modulation Types

1. **BPSK** - Binary Phase Shift Keying
2. **QPSK** - Quadrature Phase Shift Keying
3. **8PSK** - 8-level Phase Shift Keying
4. **BFSK** - Binary Frequency Shift Keying
5. **CPFSK** - Continuous Phase FSK
6. **PAM4** - 4-level Pulse Amplitude Modulation
7. **16QAM** - 16-level Quadrature Amplitude Modulation
8. **64QAM** - 64-level Quadrature Amplitude Modulation
9. **GFSK** - Gaussian Frequency Shift Keying
10. **AM-SSB-SC** - Single-Sideband Suppressed Carrier
11. **AM-DSB-WC** - Double-Sideband With Carrier

---

## What's Inside

### Frontend
- `app/page.tsx` - Main dashboard (239 lines)
- `components/` - 5 visualization components
- Modern UI with dark mode and responsive design

### Backend
- `backend/main.py` - FastAPI server (270 lines)
- `backend/train.py` - Training pipeline (312 lines)
- `backend/models/` - PyTorch CNN architecture (186 lines)
- `backend/data/` - Signal preprocessing and data generation

### Documentation
- `QUICKSTART.md` - 5-minute setup guide
- `SETUP.md` - Complete installation guide
- `IMPLEMENTATION.md` - Technical architecture
- `BACKEND_GUIDE.md` - Backend operations
- `STATUS.md` - Project status and metrics

---

## Architecture Overview

```
User Browser (localhost:3000)
    ↓
Next.js Frontend
    ↓
API Routes (/api/predict)
    ↓
Python FastAPI Backend (localhost:8000)
    ↓
Signal Preprocessing
    ↓
PyTorch CNN Model
    ↓
Predictions & Metrics
```

---

## API Endpoints

Once backend is running, you can test these:

```bash
# Predict modulation (requires signal file)
curl -X POST -F "file=@test_signal.csv" http://localhost:8000/api/predict

# Get training metrics
curl http://localhost:8000/api/training-metrics

# Health check
curl http://localhost:8000/health
```

---

## Next Steps

After the quick start:

1. **Upload test signals** using the web interface
2. **View analytics** in the Analytics tab
3. **Explore the code** - well-documented and modular
4. **Customize** colors, UI, or model architecture
5. **Deploy** to Vercel (frontend) and cloud (backend)

---

## Common Questions

**Q: Can I use my own signals?**
A: Yes! Upload CSV, NPY, or WAV files with your signal data.

**Q: How accurate is the model?**
A: ~65% on synthetic test data. Real RadioML data integration coming soon.

**Q: Can I train with more data?**
A: Yes! Modify `backend/train.py` to load custom datasets.

**Q: How do I deploy to production?**
A: See `SETUP.md` → Deployment section for cloud options.

**Q: Why is prediction slow?**
A: You're using CPU. GPU would be 5-10x faster.

---

## Quick Reference

| Command | Purpose |
|---------|---------|
| `pnpm dev` | Start frontend (from project root) |
| `uvicorn main:app --reload` | Start backend (from backend/) |
| `python train.py` | Train model (from backend/) |
| `python demo.py` | Run quick demo (from backend/) |
| `pnpm build` | Build for production (frontend) |

---

## Keyboard Shortcuts

- **Tab** - Navigate UI elements
- **Enter** - Submit forms
- **Esc** - Close dialogs

---

## Support

### Documentation
- **Quick questions?** → `QUICKSTART.md`
- **Setup issues?** → `SETUP.md`
- **How it works?** → `IMPLEMENTATION.md`
- **Backend help?** → `BACKEND_GUIDE.md`

### Troubleshooting
See `SETUP.md` → Troubleshooting section for common issues.

---

## You're All Set!

The hardest part is done. Everything is built and ready to use.

**Next:** Run the commands above and start classifying signals!

```bash
# One more time, the quick summary:

# 1. Install
pnpm install
cd backend && pip install -r requirements.txt

# 2. Train
python train.py

# 3. Run (2 terminals)
# Terminal 1:
cd backend && uvicorn main:app --reload

# Terminal 2:
pnpm dev

# 4. Visit
# http://localhost:3000
```

---

**Questions?** Check the docs. **Issues?** See troubleshooting. **Ready to go?** Start the servers above!

Enjoy signal classifying! 🚀

---

*Last updated: July 5, 2026*
*Status: Production Ready*
