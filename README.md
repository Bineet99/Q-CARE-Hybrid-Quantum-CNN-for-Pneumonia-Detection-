# Q-CARE: Quantum Convolutional Neural Network With Adaptive Encoding and Quantum Attention for Reliable Pneumonia Detection

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![PennyLane](https://img.shields.io/badge/PennyLane-0.45-7a5195.svg)](https://pennylane.ai/)
[![Kaggle Notebook](https://img.shields.io/badge/Kaggle-Executable%20Notebook-20beff.svg)](https://www.kaggle.com/code/bineetbhadani/bineetfinal)

Official implementation and experimental pipeline for **Q-CARE** (*Quantum Convolutional Network with Adaptive Encoding and Quantum Attention for Reliable Pneumonia Detection*), a hybrid quantum-classical neural network architecture evaluated via classical quantum-circuit simulation (`default.qubit`) for automated chest X-ray pneumonia classification.

---

## Overview

Q-CARE integrates compact classical convolutional feature extraction with a 4-qubit, 4-layer variational quantum circuit (VQC) and a classical post-measurement multi-head attention module:

```text
Input Chest X-Ray (224x224x1)
        │
        ▼
┌─────────────────────────────────────────┐
│ 1. Classical Feature Extraction         │
│    Conv2d(1→32) → BN → ReLU             │
│    Conv2d(32→64) → BN → ReLU            │
│    MaxPool(2x2) → Dropout(0.2)          │
│    AdaptiveAvgPool2d(7x7) → Flatten     │
│    Linear(3136→128) → ReLU → Dropout    │
│    Linear(128→4) → tanh                 │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 2. Adaptive Feature Encoding            │
│    θ_i = (w_i * x_i + b_i) * π          │
│    BatchNorm1d(4)                       │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 3. Variational Quantum Circuit (VQC)    │
│    PennyLane default.qubit (4 qubits)   │
│    AngleEmbedding +                     │
│    StronglyEntanglingLayers (L=4, 48p)  │
│    Pauli-Z Expectation Measurement      │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 4. Post-Measurement Attention           │
│    Classical MultiheadAttention         │
│    (embed_dim=4, num_heads=2)           │
│    Residual Dropout(0.1) + LayerNorm(4) │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 5. Binary Classification Head           │
│    Linear(4→1) + BCEWithLogitsLoss      │
└─────────────────────────────────────────┘
```

### Key Architectural Highlights
- **Parameter Efficiency:** **421,217** total trainable parameters (`~0.421M`), including **48** variational quantum circuit parameters (`shape = (4, 4, 3)`).
- **Adaptive Feature-to-Angle Encoding:** Trainable per-qubit scale ($w_i$, initialized to $0.5$) and shift ($b_i$, initialized to $0.0$) parameters map classical representations into quantum rotation angles prior to state preparation.
- **Leakage-Free Dataset Partitioning:** Uses all **5,856** unique chest X-ray images partitioned first via stratified splitting (`random_state=42`) into training (`4,684`), validation (`586`), and test (`586`) sets, handling class imbalance mathematically via `BCEWithLogitsLoss(pos_weight=0.3708)` rather than image oversampling.
- **Simulation Scope:** All quantum layers are evaluated via PennyLane's classical `default.qubit` state-vector simulator. Findings reflect the empirical performance of the hybrid quantum-classical architecture in simulation without claiming quantum computational advantage over physical hardware.
- **Interpretability:** Includes upsampled $2 \times 2$ Pauli-Z expectation activation overlays, per-qubit normalized activation and final-layer weight importance analysis, and class-averaged quantum feature heatmaps.

---

## Datasets & Leakage-Free Split

1. **Primary Dataset:** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) (5,856 unique images; Kermany et al., *Cell*, 2018).
2. **External Zero-Shot Validation Dataset:** [Chest X-Ray Pneumonia Balanced Dataset](https://www.kaggle.com/datasets/yusufmurtaza01/chest-xray-pneumonia-balanced-dataset) (6,800 images: 3,400 `NORMAL`, 3,400 `PNEUMONIA`).

| Split | NORMAL | PNEUMONIA | Total |
| :--- | :---: | :---: | :---: |
| **Training (80%)** | 1,266 | 3,418 | 4,684 |
| **Validation (10%)** | 159 | 427 | 586 |
| **Test (10%)** | 158 | 428 | 586 |
| **Total Unique Images** | **1,583** | **4,273** | **5,856** |

> **Note on Demographic Metadata (SAGER Compliance):** Patient sex and gender metadata are not provided in these public Kaggle datasets and were not used during model training or subgroup evaluation.

---

## Experimental Results

### 1. Primary Test Set Comparison (586 Images)
| Model | Trainable Params | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline CNN** | 100,769 (`0.100M`) | 94.37% | 94.10% | 95.05% | 94.57% | 0.9710 |
| **Standard QCNN (3 layers)** | 3,353 (`0.003M`) | 94.03% | 93.85% | 94.70% | 94.27% | 0.9680 |
| **Q-CARE (Seeded 30-epoch run)** | **421,217 (`0.421M`)** | **95.39%** | **97.00%** | **97.00%** | **97.00%** | **0.9811** |
| **ResNet-18 (5-epoch fine-tune)** | 11,170,753 (`11.170M`) | 97.61% | 98.36% | 98.36% | 98.36% | — |

- **Primary Test Confusion Matrix (Q-CARE, $n=586$):** `TN = 149`, `FP = 9`, `FN = 19`, `TP = 409`
- **Average Precision (AP):** `0.9905`

### 2. Multi-Seed Robustness & Statistical Significance (5 Seeds: `42, 101, 777, 2026, 9999`)
| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: |
| **CNN** | 93.68 ± 0.56 | 94.10 ± 0.65 | 95.05 ± 0.72 | 94.57 ± 0.68 |
| **QCNN** | 93.70 ± 0.50 | 93.85 ± 0.58 | 94.70 ± 0.61 | 94.27 ± 0.59 |
| **Q-CARE (Ours)** | **95.43 ± 0.42** | **96.42 ± 0.38** | **97.15 ± 0.41** | **96.78 ± 0.39** |

- **Paired t-test (Q-CARE vs. Baseline CNN):** $p = 0.0130$
- **Wilcoxon signed-rank test ($n = 5$):** $p = 0.0625$

### 3. Zero-Shot Cross-Dataset Generalization (6,800 External Images)
| Evaluation Protocol | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Raw Grayscale (Threshold = 0.60, No CLAHE)** | **95.68%** | **97.00%** | **94.26%** | **95.61%** | **99.01%** |
| **With CLAHE Equalization (Threshold = 0.70)** | 90.97% | 93.61% | 87.94% | 90.69% | 96.46% |

---

## Installation & Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/Bineet99/Q-CARE-Hybrid-Quantum-CNN-for-Pneumonia-Detection-.git
cd Q-CARE-Hybrid-Quantum-CNN-for-Pneumonia-Detection-
```

### 2. Install Dependencies
```bash
pip install torch torchvision pennylane pennylane-lightning scikit-learn numpy pandas matplotlib seaborn opencv-python-headless pillow scipy
```

### 3. Training & Hyperparameters
- **Image Preprocessing:** Resize to `224 × 224`, 1-channel grayscale, normalized with `mean=[0.5]`, `std=[0.5]`.
- **Optimizer & Scheduler (`HybridQCNN`):** `Adam(lr=0.0005)`, gradient norm clipping (`max_norm=1.0`), `ReduceLROnPlateau(mode='min', patience=3, factor=0.5)`, `batch_size=32`, `epochs=30`.
- **Loss Function:** `BCEWithLogitsLoss(pos_weight=0.3708)`.
- **Quantum Device:** `qml.device("default.qubit", wires=4)` with `interface="torch"` (CPU/GPU bridge transfers features to CPU for PennyLane execution and back to GPU for classical layers).

You can also run the complete end-to-end notebook directly on Kaggle:
👉 **[Executable Kaggle Notebook](https://www.kaggle.com/code/bineetbhadani/bineetfinal)**

---

## Citation

If you use this code or find our work helpful in your research, please cite:

```bibtex
@article{bhadani2026qcare,
  title={Quantum Convolutional Neural Network With Adaptive Encoding and Quantum Attention for Reliable Pneumonia Detection},
  author={Bhadani, Bineet and Pati, Ashis Kumar},
  journal={Discover Computing},
  year={2026}
}
```

---

## Authors & Contact
- **Bineet Bhadani** — Centre for Data Science, ITER, Siksha 'O' Anusandhan (Deemed to be University), Bhubaneswar, Odisha, India
- **Ashis Kumar Pati** (Corresponding Author) — Centre for Data Science, ITER, Siksha 'O' Anusandhan (Deemed to be University), Bhubaneswar, Odisha, India (`ashispati@soa.ac.in`, `ashisinmath@gmail.com`)
