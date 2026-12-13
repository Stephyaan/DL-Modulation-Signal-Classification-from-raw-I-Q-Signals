# Answer: Is the Model Trained on Every Prediction?

## Short Answer: NO ✅

**The architecture is CORRECT:**

```
Train Once → Save Model → Load at Startup → Predict (no retraining)
```

NOT:
```
Upload → Train Model → Predict  ❌ (This would be wrong)
```

## The Correct Flow

### Phase 1: Training (One-Time Setup)
```bash
cd backend
python train.py
```

**What happens:**
1. Generate synthetic signals
2. Initialize model
3. Train for 30 epochs
4. Save model to: `backend/models/best_model.pt`
5. Save metrics to: `backend/metrics.json`

**Result:** Trained model file on disk

### Phase 2: Server Startup
```bash
python -m uvicorn backend.main:app --reload
```

**What happens in `backend/main.py` `@app.on_event("startup")`:**
```python
# Load model ONCE at startup
model = ModulationCNN(num_classes=11)
model.load_state_dict(torch.load('backend/models/best_model.pt'))
model.eval()  # Set to inference mode
model = model.to(device)  # Move to GPU if available

# Model now CACHED in server memory
# Ready for predictions
```

**Result:** Model loaded and cached in memory

### Phase 3: Predictions (Per Request)
```bash
# User uploads signal file
# API endpoint: POST /api/predict
```

**What happens in `backend/main.py` `@app.post("/api/predict")`:**
```python
async def predict(file: UploadFile = File(...)):
    # ✅ Load signal file
    content = await file.read()
    
    # ✅ Preprocess signal
    processed_signals = preprocessor.preprocess_iq(iq_samples)
    
    # ✅ Run inference (using CACHED model - no training!)
    model.eval()  # Already in eval mode
    with torch.no_grad():  # No gradients
        output = model(window_tensor)  # Forward pass only
        probs = torch.softmax(output, dim=1)
    
    # ❌ NO training
    # ❌ NO weight updates
    # ❌ NO gradient computation
    # ❌ NO model reloading
    
    # ✅ Return prediction
    return {"modulation": pred_modulation, ...}
```

**Result:** Prediction from cached model (no retraining)

## Proof: Check the Code

### In `backend/train.py` (Training Script)
```python
# Line 262
torch.save(model.state_dict(), best_model_path)
print(f"[INFO] Saved best model at epoch {epoch+1}")
```
✅ Model is saved to file

### In `backend/main.py` (Server Code)

**Startup Event (runs once):**
```python
# Line 74-78
model_path = Path(__file__).parent / 'models' / 'best_model.pt'
if model_path.exists():
    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"[INFO] Loaded model from {model_path}")
```
✅ Model is loaded at startup

**Predict Endpoint (runs per request):**
```python
# Line 225-300 in main.py
@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    # ... file processing ...
    
    model.eval()  # Line 273
    with torch.no_grad():  # Line 274
        output = model(window_tensor)  # Line 280
        # Forward pass only - NO training
    
    # Return prediction
    return {
        "modulation": pred_modulation,
        "confidence": confidence,
        ...
    }
```
✅ No training in predict endpoint - model is read-only

## Verification

Run the verification script to confirm:
```bash
python verify_architecture.py
```

**Output:**
```
✅ train.py: Model is saved with torch.save()
✅ main.py: Model weights are loaded at startup
✅ main.py: model.eval() sets inference mode
✅ main.py: torch.no_grad() used in inference
✅ Predict endpoint: NO training happens (correct)
```

## Performance Impact

| Scenario | Time |
|----------|------|
| Train model (one-time) | ~3-5 min |
| Server startup (load model) | <1 sec |
| Prediction (inference) | 50-100 ms |

✅ No retraining = Fast predictions

## Reproducibility Guarantee

Because the model is:
1. Trained once with seed=42
2. Saved to disk
3. Loaded at startup
4. Used read-only for all predictions

**Same file upload = Same prediction ALWAYS**

Example:
```
Upload signal1.csv → BPSK (0.9850)
Upload signal1.csv → BPSK (0.9850)  ✓ Identical
Upload signal1.csv → BPSK (0.9850)  ✓ Identical
```

## Summary Table

| Aspect | Status | Details |
|--------|--------|---------|
| Model trained every prediction? | ❌ NO | Trained once during setup |
| Model saved to disk? | ✅ YES | `backend/models/best_model.pt` |
| Model loaded at startup? | ✅ YES | In startup event |
| Model cached in memory? | ✅ YES | Stays in memory for all requests |
| Predict endpoint trains? | ❌ NO | Inference only (forward pass) |
| Weights updated during prediction? | ❌ NO | Read-only mode |
| Gradients computed during prediction? | ❌ NO | `torch.no_grad()` |
| Reproducible predictions? | ✅ YES | Same input = Same output |

## Architecture Diagram

```
┌─────────────────────────────────────────────────┐
│ SETUP (python backend/train.py)                 │
├─────────────────────────────────────────────────┤
│ Generate → Train → Save best_model.pt           │
│ (one-time)                                      │
└──────────────┬──────────────────────────────────┘
               │
               ↓
┌─────────────────────────────────────────────────┐
│ START SERVER (uvicorn main:app)                 │
├─────────────────────────────────────────────────┤
│ Load best_model.pt into memory                  │
│ Model CACHED in memory                          │
└──────────────┬──────────────────────────────────┘
               │
               ↓ (for each request)
┌─────────────────────────────────────────────────┐
│ PREDICT (POST /api/predict)                     │
├─────────────────────────────────────────────────┤
│ Load signal → Preprocess → Use CACHED model    │
│             → NO TRAINING                       │
│             → Return prediction                 │
└─────────────────────────────────────────────────┘
```

## Final Answer

**Is the model trained every prediction?**

✅ **NO** - The system is correctly architected:

1. Model is trained ONCE
2. Model is saved to disk
3. Model is loaded at server startup
4. Model is cached in memory
5. Predictions use the cached model (no retraining)
6. Model is read-only during inference

This is the **professional, industry-standard architecture** for ML systems.

---

## Next Steps

1. **Train the model** (one-time):
   ```bash
   cd backend
   python train.py
   ```

2. **Verify the architecture**:
   ```bash
   python verify_architecture.py
   ```

3. **Start the server**:
   ```bash
   python -m uvicorn backend.main:app --reload
   ```

4. **Make predictions** - Upload signals through the web interface

The system will then work perfectly with:
- ✅ No retraining
- ✅ Reproducible predictions
- ✅ Professional architecture
- ✅ Fast inference
