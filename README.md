# 🩺 BUSI Breast Ultrasound Classification — Assignment 3
## Depthwise Separable Convolutions & MobileNetV2

Built on **Assignment 2** (ResNet50 transfer learning). This assignment focuses on **proper loss function design**, ELU activation, and computationally efficient architectures using DSC.

---

## 📌 Assignment Focus
- Satisfy all **3 desirable properties of a loss function**
- Prove **no vanishing gradient** through ELU + MobileNetV2 residual connections
- **Part A:** Replace standard conv head with DSC — observe the loss
- **Part B:** Train MobileNetV2 — report accuracy + trainable parameters

---

## 🗂️ Dataset — BUSI (780 images, masks excluded)

| Class | Images | Class Weight |
|---|---|---|
| Benign | 437 (56%) | 0.5956 |
| Malignant | 210 (27%) | 1.2358 |
| Normal | 133 (17%) | 1.9534 |

**Split:** 545 train / 115 val / 120 test — patient hold-out, zero overlap verified

---

## 🔑 Core Theory

### Loss Function — Categorical Cross-Entropy (satisfies all 3 properties)
| Property | Proof |
|---|---|
| Monotonically increasing | L = −Σ y·log(p). As p decreases, −log(p) increases → single minimum, no oscillation |
| Differentiable | dL/dz = y_pred − y_true — smooth everywhere, gradient always defined |
| Faster convergence | Gradient ∝ error — large error → fast update, small error → fine adjustment |

### Activation — ELU (ideal)
- **ReLU problem:** f'(x) = 0 for all x < 0 → dead neurons
- **ELU proof:** f'(x) = α·e^x > 0 for all x < 0 → gradient never zero, no dead neurons
- **vs Leaky ReLU:** ELU output centred near zero → balanced gradient updates → faster convergence

---

## 📋 Results

### Part A — ResNet50 + DSC Head + ELU

| Metric | Value |
|---|---|
| Test Accuracy | **67.50%** |
| Macro F1 | 55.15% |
| Trainable Params (Phase 1) | 1,143,939 |
| DSC Saving (K=3, Cout=512) | 88.7% fewer computations |

**DSC formula:** `C(DSC)/C(RC) = (1/Cout) + (1/K²)`

### Part B — MobileNetV2 + ELU

| Metric | Value |
|---|---|
| Test Accuracy | **65.00%** |
| Macro F1 | 50.51% |
| Total Params | 2,603,843 |
| Trainable Params (Phase 1) | 345,219 |
| vs ResNet50 | **89.5% fewer parameters** |

**MobileNetV2 vanishing gradient proof (residual connections):**
```
output = F(x) + x
∂L/∂x = ∂L/∂F(x) · (∂F(x)/∂x + 1)
The +1 ensures gradient ≥ 1 — cannot vanish regardless of depth
```

---

## 📊 Final Comparison

| Model | Accuracy | Macro F1 | Trainable Params |
|---|---|---|---|
| Assignment 2 — ResNet50 + ReLU | 75.83% | 74.04% | 1,116,419 |
| Part A — ResNet50 + DSC + ELU | 67.50% | 55.15% | 1,143,939 |
| Part B — MobileNetV2 + ELU | 65.00% | 50.51% | 345,219 |

**Key observation:** MobileNetV2 achieves 89.5% fewer parameters. Lower accuracy reflects a data-limited setting (545 training images) — the frozen backbone needs more data to adapt from ImageNet to ultrasound features.

---

## 🚀 How to Run

1. Open `BUSI_DSC_MobileNet_ASSN3.ipynb` in **Google Colab**
2. Set Runtime → **GPU (T4)**
3. Run cells top to bottom
4. Upload `kaggle.json` when prompted

---

## 📁 Files

| File | Description |
|---|---|
| `BUSI_DSC_MobileNet_ASSN3.ipynb` | Main notebook — Part A + Part B |
| `BUSI_Assignment3_Report.docx` | Full report with plots and analysis |
| `README_Assignment3.md` | This file |

---

## 🛠️ Requirements
```
tensorflow >= 2.19
opencv-python
scikit-learn
matplotlib
seaborn
kaggle
```
