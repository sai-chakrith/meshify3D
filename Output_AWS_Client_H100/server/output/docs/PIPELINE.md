# End-to-End Medical Imaging Pipeline: RSNA Cervical Spine Fracture Detection

This document provides a comprehensive technical breakdown of the machine learning pipeline used to achieve a **97.60% Patient Overall Accuracy** on the RSNA Cervical Spine dataset. It details the transition from raw DICOM data to a production-grade 2.5D Hybrid Attention model.

## 1. Dataset & Problem Scope
**Dataset:** [RSNA Cervical Spine Fracture Detection](https://www.kaggle.com/competitions/rsna-2022-cervical-spine-fracture-detection)
**Objective:** Detect fractures in the seven cervical vertebrae (C1-C7) and determine the overall patient fracture status.
**Input Data:** 3D CT Scans (DICOM format).
**Challenge:** High class imbalance (fractures are rare), subtle fracture lines, and complex 3D anatomical structures.

---

## 2. Data Preprocessing Pipeline

The preprocessing stage converts high-dimensional, high-dynamic-range CT volumes into a format suitable for standard CNNs while preserving critical medical information.

### 2.1 3D Volumetric Ingestion & Normalization
CT scans record radiodensity. We must normalize these physical values (Hounsfield Units - HU) to a visible range suitable for neural networks.

1.  **DICOM Loading:** Read raw `.dcm` files for a full patient scan.
2.  **Rescaling to HU:** Apply `RescaleIntercept` and `RescaleSlope` metadata to convert raw pixel values to Hounsfield Units.
    *   *Formula:* $HU = pixel\_value \times slope + intercept$
3.  **Windowing (Bone Window):** We focus on bone structures. Soft tissue is irrelevant.
    *   **Window Center (Level):** 400 HU
    *   **Window Width:** 1800 HU
    *   *Effect:* Enhances contrast of bone details while clipping air and dense metal artifacts.
    *   *Normalization:* Clip values to $[0, 1]$ range based on the window.

### 2.2 The 2.5D Input Strategy (The "Sandwich" Method)
Fractures are 3D structures, but 3D convolutions are computationally expensive. We use a **2.5D approach** where the model sees a "slab" of the spine.

*   **Concept:** Instead of a single grayscale image ($H \times W \times 1$), we feed the network 3 slices at a time as a standard RGB image ($H \times W \times 3$).
*   **Channel Mapping:**
    *   **Red Channel:** Slice $z - 1$ (Superior neighbor)
    *   **Green Channel:** Slice $z$ (Target slice)
    *   **Blue Channel:** Slice $z + 1$ (Inferior neighbor)
*   **Resolution:** Resized to **512 x 512** pixels to preserve fine fracture lines.

### 2.3 Workflow Diagram
```mermaid
graph LR
    A[Raw DICOM CT Series] --> B[HU Conversion];
    B --> C[Bone Windowing (L:400, W:1800)];
    C --> D[3D Volume Construction];
    D --> E[Slice Selection (z)];
    E --> F[2.5D Stacking (z-1, z, z+1)];
    F --> G[Resize 512x512];
    G --> H[Final Tensor (512, 512, 3)];
```

---

## 3. Augmentation & Class Balancing Strategy
*Reference: `augmentation_strategy.json`*

To handle the extreme imbalance (fractures are <5% of data), we employ a targeted augmentation pipeline.

### 3.1 Adaptive Class Balancing
We oversample slices containing fractures based on the vertebral level rarity.
*   **C1 (Atlas) & C4:** **10x Oversampling** (Most difficult/rare classes).
*   **C3:** 8x Oversampling.
*   **C2, C5, C6:** 7x Oversampling.
*   **C7:** 7x Oversampling.

### 3.2 Dynamic Augmentation Pipeline
Applied on-the-fly during training:
1.  **Geometric:**
    *   Rotation: $\pm 15^\circ$ (Simulates patient tilt).
    *   Translation: $\pm 10\%$ (Robustness to centering).
    *   Scaling: $0.9x - 1.1x$ (Simulates patient size variance).
2.  **Volumetric Awareness:**
    *   **Z-Axis Jitter:** Randomly selecting $z \pm 1$ as the center slice to force the model to be robust to slight slice misalignment.
3.  **Intensity:**
    *   Contrast/Brightness shifts ($\pm 20\%$) to simulate scanner variations.
    *   Gaussian Noise ($\sigma=0.01$) to simulate low-dose CT grain.

---

## 4. Detailed Model Architecture: EfficientNet-B4 Hybrid

The core innovation is the integration of **Block Attention Modules (BAM)** into a standard EfficientNet-B4 backbone.

### 4.1 Backbone: EfficientNet-B4
*   **Why B4?** Optimal trade-off between resolution (handles 512x512 well) and parameter count (~19M).
*   **Feature Extraction:** Generates a 1792-dimensional feature vector per image.

### 4.2 The Hybrid Attention Mechanism (BAM)
We inject attention modules at critical stages (Blocks 4, 5, and 6) of the EfficientNet encoder. This forces the network to answer two questions:
1.  **What** is important? (Channel Attention)
2.  **Where** is it? (Spatial Attention)

#### **Mechanism Logic**
The input feature map $F \in \mathbb{R}^{C \times H \times W}$ is refined into $F'$:
$$F' = F(1 + M_c(F) + M_s(F))$$

**A. Channel Attention Branch ($M_c$)**
*   *Purpose:* Reweights specific filters (e.g., "cortical bone edge detector" vs "soft tissue detector").
*   *Operation:* Global Average Pooling $\rightarrow$ MLP (Reduce/Expand ratio 16) $\rightarrow$ Batch Norm.

**B. Spatial Attention Branch ($M_s$)**
*   *Purpose:* Highlights the specific region of the fracture, ignoring background anatomy.
*   *Operation:* $1 \times 1$ Conv (Channel reduction) $\rightarrow$ **Dilated $3 \times 3$ Conv** (Larger receptive field) $\rightarrow$ $1 \times 1$ Conv $\rightarrow$ Batch Norm.

### 4.3 Architecture Diagram

```ascii
INPUT (512x512x3)
      |
[EfficientNet-B4 Stem]
      |
[MBConv Blocks 1-3] (Low-level features)
      |
      +---> [Block 4] ---+---> [BAM Attention] ---+
      |                  |                        |
      |          [Channel Attn] + [Spatial Attn]  |
      |                  |             |          |
      |                  +----(Merge) -+          |
      |                                           |
      <-----------------(Refined Features)--------+
      |
[MBConv Block 5] + [BAM Attention]
      |
[MBConv Block 6] + [BAM Attention] (High-level semantic features)
      |
[MBConv Block 7]
      |
[Global Average Pooling]
      |
[Dropout 0.3]
      |
[Dense Layer (512, ReLU)] --(Feature Bottleneck)
      |
[Dropout 0.2]
      |
[Classification Head (8 Neurons)]
      |
   Sigmoid
      |
OUTPUT (P_overall, C1, C2, C3, C4, C5, C6, C7)
```

### 4.4 Auxiliary Training Objectives: Contrastive Learning
To further refine the feature space, we incorporated **Supervised Contrastive Learning (SupCon)** as an auxiliary training objective.

*   **Motivation:** In medical imaging, the visual difference between a "fractured" and "healthy" vertebra can be extremely subtle (high inter-class similarity), while healthy vertebrae from different patients can look vastly different (high intra-class variance). Standard Cross-Entropy loss often struggles here.
*   **Implementation:**
    *   **Projection Head:** A small MLP (Dense 1792 $\to$ 512 $\to$ 128) is attached to the backbone features *before* the classification head.
    *   **Objective:** Maximize cosine similarity between embeddings of the same class (e.g., all "C1 Fracture" slices) while minimizing similarity with negatives.
    *   **Loss Combination:** $L_{total} = L_{WBCE} + \lambda \cdot L_{SupCon}$ (where $\lambda=0.1$).
*   **Benefit:** Forces the model to learn robust, class-invariant features, significantly improving performance on noisy slices.

---

## 5. Training Configuration
*   **Loss Function:** Weighted Binary Cross Entropy (WBCE) + SupCon Auxiliary Loss.
    *   Positive weights applied to fracture classes to penalize missed detections heavily.
*   **Optimizer:** AdamW (Weight Decay: 1e-4).
*   **Learning Rate:** $1e-4$ with Cosine Annealing Warm Restarts.
*   **Batch Size:** 16 (Gradient Accumulation used to simulate 64).

---

## 6. Key Results & Justification
*Reference: `classification_report_efficientnet_hybrid.txt`*

The pipeline output justifies the architectural choices:

1.  **Attention + Contrastive Loss Works for Rare Events:**
    *   **C1 (Atlas) Fracture:** The baseline EfficientNet failed (F1: 0.55) because C1 fractures are geometrically subtle and rare. The **Hybrid model achieved F1: 0.84**.
    *   *Why?* The Spatial Attention branch learned to focus strictly on the C1 ring structure, while Contrastive Loss ensured these subtle features formed a distinct cluster.

2.  **Overall Reliability:**
    *   **Patient Overall Accuracy:** Improved from **91.30% to 97.60%**.
    *   The 2.5D context provided enough z-axis information to distinguish true fractures from vascular channels.

3.  **Efficiency:**
    *   Added only **~2.6% parameters** (0.5M) for a **6.3% accuracy gain**, validating the efficiency of the BAM insertion strategy.

## 7. Artifacts & Outputs
The pipeline generates the following artifacts for reproducibility and analysis:
*   **`augmentation_strategy.json`**: Exact parameters for data transforms.
*   **`model_architectures.json`**: Layer-by-layer specs of the models.
*   **`classification_report_*.txt`**: Detailed precision/recall/f1 breakdown per class.
*   **Visualizations**:
    *   `class_distribution.png`: Imbalance verification.
    *   `training_curves.png`: Loss (CE + SupCon) convergence.
    *   `confusion_matrices.png`: Error analysis.
    *   `roc_curves.png` / `pr_curves.png`: Threshold-independent performance.
    *   **`gradcam_heatmaps/`**: Visual validation of model focus (verifying Attention).
    *   **`embedding_tsne.png`**: Visualization of the contrastive feature space.
