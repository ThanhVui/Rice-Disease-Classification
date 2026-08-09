<div align="center">

# 🌾 Olympic AI 2026 - Rice Disease Classification

**An Advanced Deep Learning approach to detect and classify 8 different rice leaf diseases using EfficientNet-B2.**

[![Kaggle](https://img.shields.io/badge/Kaggle-Competitions-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/fptu-can-tho-olympic-ai-2026)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)

</div>

---

## 📖 Introduction

This project aims to build an AI model capable of classifying diseases on rice leaves accurately from images. Leveraging **EfficientNet-B2** and advanced custom data augmentation techniques, the model is highly robust to poor image quality and varying environmental conditions.

- **Objective:** Classify 8 types of rice leaf conditions/diseases.
- **Core Model:** EfficientNet-B2 (via `timm` library).
- **Primary Metric:** F1-macro Score.
- **Frameworks:** PyTorch, TIMM, Scikit-learn.

<div align="center">
  <img src="images/image-01.png" alt="Rice Disease Banner" width="100%" />
</div>

---

## 🗂️ Project Structure

```text
Olympic-AI-2026-TTV/
├── olympic-ai-2026-ttv-speedup-v5.ipynb    # Main Jupyter Notebook
├── submission.csv                          # Kaggle submission file
├── README.md                               # Project documentation
├── images/                                 # Visualization assets
└── models/
    ├── best_efficientnet_rice_f1.pth       # Trained model weights (best)
    └── link_file_weights.txt               # Link to download weights
```

---

## 🌾 Disease Categories (Classes)

The model is trained to recognize 8 distinct conditions affecting rice leaves:

| Class ID | Disease Name | Description |
|:---:|---|---|
| 0️⃣ | **Bacterial Leaf Blight** | Yellowing and drying of leaves caused by bacteria. |
| 1️⃣ | **Brown Spot** | Oval/cylindrical brown spots on leaves. |
| 2️⃣ | **Healthy Rice Leaf** | Normal, healthy leaf without any disease. |
| 3️⃣ | **Leaf Blast** | Spindle-shaped spots with gray centers (highly destructive). |
| 4️⃣ | **Leaf Scald** | Zonate lesions usually starting from leaf tips. |
| 5️⃣ | **Narrow Brown Leaf Spot** | Short, linear brown lesions. |
| 6️⃣ | **Rice Hispa** | Damage caused by the Rice Hispa beetle (scraping tissue). |
| 7️⃣ | **Sheath Blight** | Oval spots on the leaf sheath spreading upwards. |

<div align="center">
  <img src="images/image-02.png" alt="Dataset Distribution" width="80%" />
  <p><i>Figure 1: Dataset samples and distributions</i></p>
</div>

---

## 🔬 Custom Augmentation Strategy

To tackle noisy datasets and improve generalization, a robust, custom augmentation pipeline was implemented.

| Technique | Probability | Purpose |
|---|:---:|---|
| **RandomShadow** | 30% | Simulates varying sunlight and shadows. |
| **RandomJPEGCompression** | 30% | Simulates poor quality/compressed mobile photos. |
| **RandomMotionBlur** | 20% | Handles blurry images due to camera shake. |
| **RandomMoirePattern** | 35% | Simulates screen-scanning artifacts. |
| **RandomChromaticAberration** | 25% | Simulates cheap lens color fringing. |
| **RandomStrongMotionBlur** | 25% | Adds intense blurring effects. |
| **RandomColorShiftAndSharpen** | 30% | Introduces color variance and artificial sharpening. |
| **RandomGridArtifact** | 20% | Simulates camera sensor grid errors. |
| **RandomErasing** | 30% | Occlusion data augmentation (removes patches). |

**Benefits:**
- ✅ Enhances model resilience against poor-quality field images.
- ✅ Acts as strong regularization, significantly reducing overfitting.
- ✅ **Boosts overall F1 Score by ~5-10%.**

<div align="center">
  <img src="images/image-03.png" alt="Augmentation Examples" width="80%" />
  <p><i>Figure 2: Custom Data Augmentation Examples</i></p>
</div>

---

## 🧠 Model Architecture & Training Setup

### 1. Architecture
We utilize a pre-trained **EfficientNet-B2**.
- **Input Size:** 288×288 pixels
- **Parameters:** ~7.71 Million (Trainable)
- **Regularization:** Dropout (0.35) and Stochastic Depth/DropPath (0.25).

<div align="center">
  <img src="images/image-04.png" alt="Model Architecture" width="80%" />
</div>

### 2. Training Configurations
- **Optimizer:** AdamW (lr = 5e-4, weight_decay = 5e-5)
- **Loss Function:** CrossEntropyLoss with `class_weights` (to handle imbalance) and `label_smoothing` (0.15).
- **Scheduler:** CosineAnnealingLR (T_max = 150).
- **Early Stopping:** Training halts if the Validation F1-macro score doesn't improve for 30 consecutive epochs.

---

## 📈 Results & Evaluation

The model achieved highly competitive results on the validation set:

- 🏆 **F1-macro Score:** `0.9512`
- 🎯 **Accuracy:** `0.9583`
- 📊 **ROC AUC:** `0.9920`

<div align="center">
  <img src="images/image-05.png" alt="Training Metrics" width="48%" />
  <img src="images/image-06.png" alt="Confusion Matrix" width="48%" />
  <p><i>Figure 3: Training Metrics (Loss & Accuracy) and Confusion Matrix</i></p>
</div>

<div align="center">
  <img src="images/image-07.png" alt="ROC Curves" width="60%" />
  <p><i>Figure 4: Multiclass ROC AUC Curves</i></p>
</div>

- **Observations:** The model classifies "Healthy Rice Leaf" with near-perfect accuracy. Minor confusions occur between visually similar diseases (e.g., Brown Spot ↔ Narrow Brown Leaf Spot).

---

## 🚀 Reproducibility Guide

The easiest and most reliable way to reproduce this project is by running it directly on Kaggle.

### Step 1: Preparation
1. Go to the [FPTU Can Tho Olympic AI 2026 Kaggle Competition](https://www.kaggle.com/competitions/fptu-can-tho-olympic-ai-2026).
2. Create a **New Notebook** (Python).
3. Ensure GPU accelerator is enabled (P100 or T4x2).

### Step 2: Code Execution
1. Copy the contents of `olympic-ai-2026-ttv-speedup-v5.ipynb` into your Kaggle Notebook.
2. Execute the cells sequentially:
   - **Cell 1:** Splits the dataset into 80% Train and 20% Validation.
   - **Cell 2-3:** Displays sample images and initializes Custom Augmentations.
   - **Cell 4-6:** Sets up EfficientNet-B2, DataLoaders, and Visualizations.
   - **Cell 7:** **TRAINING 🔥** (Takes ~2-4 hours). Outputs `best_efficientnet_rice_f1.pth`.
   - **Cell 8-9:** Evaluates the model (Plots Loss, Accuracy, F1, Confusion Matrix, and ROC Curves).
   - **Cell 10:** **INFERENCE** predicts on the test set and generates `my_submission.csv`.

### Step 3: Submission
Download `my_submission.csv` from the Notebook Output panel and submit it to the competition page!

---

## 💻 System Requirements (Local Setup)

If you prefer to run this locally, ensure you have:
- **Hardware:** NVIDIA GPU (CUDA compatible), Minimum 8GB RAM (16GB recommended).
- **Software:** Python 3.9+, PyTorch >= 2.0.0, TIMM >= 0.9.0, Pandas, Scikit-learn, Numpy, Matplotlib, Seaborn, Pillow.

---

<div align="center">
  <p>&copy; 2026. All Rights Reserved.</p>
</div>