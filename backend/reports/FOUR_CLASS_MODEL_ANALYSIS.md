# Four-Class Modulation Classification Model Diagnostic & SNR Analysis Report

**Model Under Test:** `backend/models/best_model_4class.pt`  
**Dataset:** RadioML 2016.10A (`RML2016.10a_dict.pkl`)  
**Target Modulations:** BPSK, QPSK, 8PSK, 16QAM (RadioML `'QAM16'`)  
**Held-Out Test Set:** 12,000 windowed samples (3,000 samples/class, exactly 150 samples/class/SNR across 20 SNR levels from -20 dB to +18 dB)  
**Evaluation Date:** October 26, 2026  

---

## 1. Executive Summary & Root Cause Analysis

### Key Performance Summary
* **Overall Test Accuracy:** **70.36%** (8,443 / 12,000 correct)
* **Macro F1-Score:** **71.29%**
* **High-SNR Accuracy ($\ge$ 0 dB):** **98.27%** (5,892 / 6,000 correct)
* **Low-SNR Accuracy (< 0 dB):** **42.45%** (2,551 / 6,000 correct)

### The Primary Cause of the 8PSK Bias
The excessive prediction of 8PSK (5,271 predictions vs. 3,000 true samples) is **almost entirely a low-SNR noise artifact, not a feature-space confusion at operational signal strengths**:

1. **Noise Concentration:**
   * **BPSK $\rightarrow$ 8PSK errors:** 797 of 808 total errors (**98.6%**) occur at SNRs below 0 dB. Only 11 occur at $\ge$ 0 dB.
   * **QPSK $\rightarrow$ 8PSK errors:** 1,046 of 1,064 total errors (**98.3%**) occur at SNRs below 0 dB. Only 18 occur at $\ge$ 0 dB.
   * **16QAM $\rightarrow$ 8PSK errors:** 744 of 776 total errors (**95.9%**) occur at SNRs below 0 dB. Only 32 occur at $\ge$ 0 dB.

2. **Why 8PSK Becomes the Noise Attractor:**
   * **Constellation Geometry & Phase Density:** 8PSK features 8 constellation points packed on the unit circle separated by only $45^\circ$ ($\pi/4$). BPSK points are separated by $180^\circ$ and QPSK by $90^\circ$. At low SNR ($\le -8\text{ dB}$), Gaussian noise smears phase estimates uniformly around the unit circle. An arbitrary noisy circular trajectory matches the distributed phase profile of 8PSK far more than the sparse, axis-aligned points of BPSK or QPSK.
   * **Linear Layer Bias Discrepancy:** In `best_model_4class.pt`, the final linear layer (`fc2`) learned the following bias vector:
     * `BPSK`: $+0.0146$
     * `QPSK`: $+0.0292$
     * `8PSK`: $\mathbf{+0.0373}$ (highest)
     * `16QAM`: $-0.2591$ (strongly suppressed)
     When pure noise inputs produce near-zero activations out of the penultimate layer, the output logits default directly to `fc2.bias`. Because 8PSK has the highest positive bias and 16QAM has a strong negative penalty, the argmax overwhelmingly selects 8PSK (and never 16QAM) in noise.
   * **Backbone Heritage (V1 Limitations):** `best_model_4class.pt` was fine-tuned from the baseline **V1 architecture** (`ModulationCNN_V1`), which uses simple 4-block Conv1D feature extraction with average pooling and no noise augmentation. On the exact same 12,000 test samples, the 11-class V1 baseline also predicts 8PSK 4,996 times, confirming that this noise vulnerability is an inherited trait of the V1 architecture.

---

## 2. Verification of Existing Implementation

| Component | File Inspected | Verification Finding | Status |
|---|---|---|---|
| **Label Mapping** | `backend/config/label_config_4class.py` | Strictly invertible: `0: BPSK`, `1: QPSK`, `2: 8PSK`, `3: 16QAM`. Correct translation of RadioML dictionary key `'QAM16'` $\leftrightarrow$ `'16QAM'`. | **VERIFIED CORRECT** |
| **Data Partitioning** | `backend/train_4class.py` | Stratified 70/15/15 split on composite keys (`class_idx_snr`) with `seed=42`. Partitions raw signals **before** windowing. Zero data leakage. | **VERIFIED CORRECT** |
| **Preprocessing** | `backend/data/preprocessor.py` | Max-absolute normalization followed by windowing to 128 samples. Identical logic applied in training, evaluation, and inference. | **VERIFIED CORRECT** |
| **Metric Calculation** | `backend/train_4class.py` | Test DataLoader uses `shuffle=False`. Ground truth aligns strictly with predictions. Scikit-learn metrics calculated correctly. | **VERIFIED CORRECT** |
| **Backbone Transfer** | `backend/models/cnn_classifier_4class.py` | Correctly transferred 30 parameter tensors from V1 (`best_model.pt`) and initialized a fresh 4-class classification head (`fc2`). | **VERIFIED CORRECT** |

**Conclusion:** No label corruption, preprocessing bugs, or data leakage exist in the pipeline.

---

## 3. Detailed Performance by SNR Level

### Summary Metrics Across All 20 SNRs (-20 dB to +18 dB)

| SNR (dB) | Overall Acc (%) | Macro F1 (%) | BPSK F1 (%) | QPSK F1 (%) | 8PSK F1 (%) | 16QAM F1 (%) | B $\rightarrow$ 8PSK | Q $\rightarrow$ 8PSK | 16Q $\rightarrow$ 8PSK | Total Pred 8PSK |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **-20** | 23.50% | 14.79% | 12.90% | 9.33% | 36.93% | 0.00% | 126 | 124 | 121 | 489 |
| **-18** | 26.17% | 17.20% | 21.20% | 8.70% | 38.89% | 0.00% | 113 | 131 | 128 | 498 |
| **-16** | 25.17% | 16.02% | 19.66% | 4.49% | 38.62% | 1.32% | 119 | 129 | 116 | 487 |
| **-14** | 25.83% | 16.99% | 17.12% | 11.28% | 39.56% | 0.00% | 121 | 123 | 113 | 482 |
| **-12** | 26.67% | 19.29% | 22.81% | 3.24% | 39.80% | 11.32% | 114 | 121 | 90 | 443 |
| **-10** | 32.17% | 28.86% | 28.46% | 9.23% | 39.65% | 38.10% | 102 | 126 | 79 | 420 |
| **-8** | 46.33% | 44.94% | 49.47% | 16.00% | 45.99% | 68.31% | 70 | 94 | 51 | 324 |
| **-6** | 62.17% | 57.83% | 77.97% | 13.56% | 56.34% | 83.44% | 27 | 106 | 23 | 276 |
| **-4** | 70.33% | 68.40% | 95.15% | 41.63% | 58.16% | 78.68% | 2 | 68 | 19 | 187 |
| **-2** | 86.17% | 85.91% | 97.67% | 80.28% | 74.74% | 90.97% | 3 | 24 | 4 | 139 |
| **0** | 96.33% | 96.31% | 99.67% | 96.37% | 92.47% | 96.73% | 1 | 4 | 2 | 142 |
| **+2** | 96.83% | 96.85% | 99.67% | 98.65% | 93.77% | 95.33% | 1 | 4 | 7 | 155 |
| **+4** | 98.00% | 98.00% | 98.68% | 98.00% | 96.67% | 98.66% | 1 | 3 | 1 | 150 |
| **+6** | 98.83% | 98.84% | 99.33% | 99.67% | 97.70% | 98.65% | 2 | 0 | 4 | 155 |
| **+8** | 98.00% | 98.01% | 99.33% | 98.01% | 96.05% | 98.65% | 2 | 2 | 4 | 154 |
| **+10** | 99.00% | 99.00% | 99.67% | 99.67% | 98.36% | 98.31% | 0 | 1 | 4 | 155 |
| **+12** | 98.50% | 98.50% | 99.00% | 99.00% | 98.04% | 97.96% | 1 | 1 | 4 | 156 |
| **+14** | 98.83% | 98.84% | 98.67% | 99.00% | 98.35% | 99.33% | 2 | 0 | 2 | 153 |
| **+16** | 99.17% | 99.17% | 99.67% | 99.00% | 98.34% | 99.67% | 1 | 1 | 1 | 151 |
| **+18** | 99.17% | 99.17% | 100.00% | 99.33% | 98.36% | 98.99% | 0 | 2 | 3 | 155 |

---

### Per-SNR Confusion Matrices (Selected Critical Operating Points)

#### Low-SNR Noise Floor (-20 dB) — Accuracy: 23.50%
```text
True \ Pred      BPSK    QPSK    8PSK   16QAM
BPSK               14      10     126       0
QPSK               16       9     124       1
8PSK               19      13     118       0
16QAM              18      11     121       0
```
*At -20 dB, signals are submerged in noise. Out of 600 samples, 489 (81.5%) are classified as 8PSK.*

#### Transition Regime (-6 dB) — Accuracy: 62.17%
```text
True \ Pred      BPSK    QPSK    8PSK   16QAM
BPSK              115       4      27       4
QPSK               19      12     106      13
8PSK               11      10     120       9
16QAM               0       1      23     126
```
*BPSK (76.7% recall) and 16QAM (84.0% recall) emerge cleanly; QPSK remains entangled with 8PSK.*

#### Threshold Boundary (0 dB) — Accuracy: 96.33%
```text
True \ Pred      BPSK    QPSK    8PSK   16QAM
BPSK              149       0       1       0
QPSK                0     146       4       0
8PSK                0       7     135       8
16QAM               0       0       2     148
```
*The 8PSK prediction bias completely vanishes. 8PSK is predicted 142 times (ground truth = 150).*

#### Clean Channel (+10 dB) — Accuracy: 99.00%
```text
True \ Pred      BPSK    QPSK    8PSK   16QAM
BPSK              150       0       0       0
QPSK                0     149       1       0
8PSK                0       0     150       0
16QAM               1       0       4     145
```
*Near-perfect separation across all four constellations.*

---

## 4. Training History & Overfitting / Underfitting Diagnosis

### Historical Epoch Progression (`backend/metrics_4class.json`)
* **Total Epochs Trained:** 30
* **Lowest Validation Loss:** **0.5771** at **Epoch 6** (Val Acc: 71.01%)
* **Highest Validation Accuracy:** **71.17%** at **Epoch 11** (Val Loss: 0.5788)
* **Final Epoch 30 Values:** Train Loss: 0.5357, Val Loss: 0.5988, Val Acc: 70.76%

### Diagnosis
1. **Convergence (Epochs 1–11):** The model rapidly converged from an initial validation loss of 0.5928 to a minimum of 0.5771 at epoch 6. Validation accuracy peaked at 71.17% at epoch 11.
2. **Mild Overfitting / Loss Divergence (Epochs 12–30):**
   * After epoch 11, training loss continued to decline from 0.5766 to 0.5357 (training accuracy rose from 70.74% to 72.93%).
   * Concurrently, validation loss drifted upward monotonically from 0.5788 to 0.6037 (ending at 0.5988), while validation accuracy stagnated between 70.2% and 70.7%.
   * The learning rate scheduler (`ReduceLROnPlateau` with patience=4) decayed the learning rate from $5\times 10^{-4}$ down to $6.25\times 10^{-5}$ by epoch 27 without further validation improvement.
3. **Suitability of Checkpoint Selection:**
   * The saved checkpoint `best_model_4class.pt` was captured at **Epoch 11** using `best_val_acc`.
   * At Epoch 11, the validation loss was 0.5788, which is within **0.0017** of the absolute minimum validation loss (0.5771 at Epoch 6).
   * **Verdict:** The saved checkpoint is **not severely overfitted**, but continued training past epoch 11 was unproductive and began overfitting noise patterns.

---

## 5. Comparison Against V1 and V2 on Identical Test Samples

All three models were evaluated using `model.eval()` on the exact same 12,000 held-out test samples (BPSK, QPSK, 8PSK, 16QAM):

| Metric | 4-Class Model (`best_model_4class.pt`) | V1 Baseline (`best_model.pt`, 4-way) | V2 Residual (`best_model_v2.pt`, 4-way) |
|---|:---:|:---:|:---:|
| **Base Architecture** | V1 (4 Conv1D Blocks) | V1 (4 Conv1D Blocks) | V2 (ResNet1D + Dual Pooling) |
| **Pretrained Source** | Transfer from V1 | Trained on 11 classes | Trained on 11 classes + AWGN |
| **Overall Accuracy** | **70.36%** | **68.38%** | **86.84%** (+16.48% pts) |
| **Macro F1-Score** | **71.29%** | **69.45%** | **86.83%** (+15.54% pts) |
| **Low-SNR Acc (< 0 dB)** | 42.45% | 38.92% | **75.12%** (+32.67% pts) |
| **High-SNR Acc ($\ge$ 0 dB)**| **98.27%** | 97.83% | **98.57%** (+0.30% pts) |
| **Total 8PSK Predictions** | 5,271 | 4,996 | **2,980** (Ground truth = 3,000) |
| **QPSK $\rightarrow$ 8PSK Errors**| 1,064 | 941 | **220** (-79.3% error reduction) |
| **BPSK $\rightarrow$ 8PSK Errors**| 808 | 753 | **99** (-87.7% error reduction) |
| **16QAM $\rightarrow$ 8PSK Errors**| 776 | 833 | **157** (-79.8% error reduction) |

### Key Insight
The V2 checkpoint achieves an astonishing **86.84% accuracy** on these exact samples without any fine-tuning. Its residual connections, dual pooling (average + max pool), and AWGN data augmentation enable it to resist collapsing into 8PSK in noise. Transfer learning from V1 instead of V2 was the single biggest architectural limitation of the current 4-class model.

---

## 6. Evaluation of Potential Improvements

| Technique | Merits | Risks / Tradeoffs | Recommendation |
|---|---|---|---|
| **Transfer from V2 Architecture** | +16.5% accuracy jump; reduces 8PSK errors by >80%; proven on existing test samples. | Requires loading `best_model_v2.pt` instead of `best_model.pt`. Model is slightly larger (3.7MB vs 670KB). | **HIGH PRIORITY (#1)** |
| **Training-Time AWGN Augmentation** | Prevents the model from memorizing low-SNR noise artifacts; enforces rotation/amplitude robustness. | Too much noise can slow training. (Recommended $\sigma \in [0.02, 0.15]$, prob=0.5). | **HIGH PRIORITY (#2)** |
| **Lower Learning Rate with Backbone Freezing** | Freezing the feature extractor or using $1\times 10^{-4}$ prevents noisy gradients from destroying pretrained weights. | Slower training if learning rate is too small. | **HIGH PRIORITY (#3)** |
| **SNR-Aware Training / Minimum SNR Threshold** | Removing samples below $-10\text{ dB}$ eliminates non-separable pure noise. | Model may be uncertain on sub-$-10\text{ dB}$ inputs if deployed in extreme noise. | **MEDIUM PRIORITY** |
| **Class-Weighted Loss** | Could penalize predicting 8PSK. | **COUNTERPRODUCTIVE.** The dataset is already balanced. At $\ge 0\text{ dB}$, 8PSK is predicted with 97% precision. Penalizing 8PSK would degrade clean 8PSK recall. | **NOT RECOMMENDED** |
| **Balanced Sampling** | Balances class frequencies. | **REDUNDANT.** Classes are already perfectly balanced (3,000 test, 14,000 train per class). Ordinary imbalance is not the cause. | **NOT APPLICABLE** |

---

## 7. Top Three Highest-Priority Improvements

### Priority 1: Switch Starting Checkpoint & Architecture to V2 (`ModulationCNN_V2`)
* **Expected Benefit:** **+15% to +17% overall accuracy boost** (projected 86%–88% accuracy) and an **$80\%$ drop in 8PSK false positives** at low SNR.
* **Implementation Cost:** Minimal (1 line CLI argument change). The existing transfer learning script `backend/train_4class.py` already supports `--checkpoint backend/models/best_model_v2.pt --source v2`.
* **Rationale:** V2 already demonstrates 86.84% accuracy on the exact same 12,000 test samples.

### Priority 2: Add Online AWGN and Random Phase Augmentation During Training
* **Expected Benefit:** Reduces residual noise bias between $-10\text{ dB}$ and $-4\text{ dB}$, hardening decision boundaries against phase drift.
* **Implementation Cost:** Low (approx. 20 lines of code in the training batch loop).
* **Rationale:** AWGN injection was the primary factor that enabled V2 to achieve 75% accuracy at low SNR compared to 42% for V1.

### Priority 3: Two-Stage Fine-Tuning with Backbone Freezing and Lower Learning Rate
* **Expected Benefit:** Eliminates the post-epoch 11 overfitting observed in `best_model_4class.pt`.
* **Implementation Cost:** Low (supported natively via `--freeze-backbone` and `--lr`).
* **Settings:**
  * Stage 1: Freeze backbone, train only the 4-class head with $\text{lr} = 1\times 10^{-3}$ for 5 epochs.
  * Stage 2: Unfreeze full network with a reduced learning rate $\text{lr} = 1\times 10^{-4}$ with early stopping (patience=4).

---

## 8. Proposed Next Training Experiment

When you are ready to retrain, run the following command:

```bash
python backend/train_4class.py \
    --checkpoint backend/models/best_model_v2.pt \
    --source v2 \
    --lr 0.0003 \
    --epochs 20 \
    --batch-size 64 \
    --seed 42 \
    --save-model backend/models/best_model_4class_v2transfer.pt \
    --save-metrics backend/metrics_4class_v2transfer.json
```

### Key Experiment Parameters:
* **Starting Weights:** `backend/models/best_model_v2.pt` (ResNet1D architecture)
* **Learning Rate:** $3\times 10^{-4}$ (lower than previous $5\times 10^{-4}$ to protect pretrained representations)
* **Epochs:** 20 (with early stopping to prevent loss divergence after epoch 10)
* **Destination:** Separate checkpoint (`best_model_4class_v2transfer.pt`) to protect the existing model.

---

## 9. Verification & Safety Log

* **Existing Checkpoints Modified:** None (`backend/models/best_model.pt`, `best_model_v2.pt`, and `best_model_4class.pt` remain untouched).
* **Existing Metrics Modified:** None (`metrics.json`, `metrics_v2.json`, `metrics_4class.json` remain untouched).
* **Model Architecture / Frontend / API:** No changes made.
* **Files Created:**
  * `backend/reports/FOUR_CLASS_MODEL_ANALYSIS.md` (this report)
  * `backend/reports/4class_snr_analysis.json` (per-SNR metrics payload)
  * `backend/reports/4class_diagnostic_report.txt` (text diagnostic summary)
  * `scratch/` helper scripts (persisted in artifact cache)
