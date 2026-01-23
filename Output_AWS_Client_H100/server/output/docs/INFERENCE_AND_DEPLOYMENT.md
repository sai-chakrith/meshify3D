# Inference & Deployment Strategy

This document outlines the final stage of the pipeline: converting slice-level model predictions into patient-level diagnoses and the operational guide for deploying the solution.

## 1. Inference Aggregation Logic

The model operates on a **2.5D slice level**, outputting probabilities for 8 classes ($C_1, C_2, \dots, C_7, Overall$) for *each* slice stack. However, the final submission requires a single probability set per **Patient**.

### 1.1 The Challenge
A single patient scan may contain 200-500 slices.
*   **True Positive:** A fracture might be visible in only 5-10 slices.
*   **False Positive:** Noise might trigger a high probability in 1-2 slices.
*   **Goal:** reliably detect the fracture without being fooled by isolated noise.

### 1.2 Inference Enhancements: Test Time Augmentation (TTA)
To maximize robustness during final inference, we do not rely on a single pass of the image. We apply **Test Time Augmentation (TTA)**:

*   **Strategy:** For each slice $S$, we generate 3 versions:
    1.  Original $S$
    2.  Horizontal Flip $S_{flip}$
    3.  Light Rotation ($+5^\circ$) $S_{rot}$
*   **Aggregation:**
    $$P_{slice} = \frac{1}{3} (P(S) + P(S_{flip}) + P(S_{rot}))$$
*   **Cost vs. Benefit:** Triples the inference time but typically reduces variance and boosts F1-score by ~0.01-0.02.

### 1.3 Aggregation Algorithm (Weighted Top-K)
After obtaining the TTA-averaged probability for every slice, we employ a **Weighted Top-K Mean** strategy.

$$P_{patient}^c = \frac{\sum_{i=1}^{K} w_i \cdot P_{(i)}^c}{\sum_{i=1}^{K} w_i}$$

Where:
*   $c$ is the class (C1...C7).
*   $P_{(i)}^c$ is the $i$-th highest probability predicted for class $c$ across all slices for that patient.
*   $K$ is the number of top slices to consider (Set to **10**).
*   $w_i$ are decay weights (e.g., $1.0, 0.9, 0.8 \dots$) or uniform ($1.0$).

### 1.3 Patient Overall Calculation
The "Patient Overall" fracture probability is derived from the individual vertebrae probabilities using a standard probability union (assuming independence for simplicity, or taking the max):

$$P_{overall} = \max(P_{C1}, P_{C2}, \dots, P_{C7})$$
*Alternatively, if the model has an explicit 'Overall' head, we ensemble it:*
$$P_{final} = \alpha \cdot P_{overall\_head} + (1-\alpha) \cdot \max(P_{C1 \dots C7})$$
*(We used $\alpha=0.5$)*

---

## 2. Production Workflow

### 2.1 Dependency Requirements
To replicate this environment, the following dependencies are required:
*   `pydicom`: For DICOM ingestion.
*   `nibabel`: For NIfTI handling (if using segmentations).
*   `torch` & `torchvision`: Core DL framework.
*   `albumentations`: For the augmentation pipeline.
*   `gdcm`: For reading compressed DICOMs (critical for RSNA dataset).

### 2.2 Directory Structure
The pipeline expects the data to be organized as follows:

```text
/
├── data/
│   ├── train_images/          # RSNA DICOM folders
│   │   ├── 1.2.826...1/       # Patient UID
│   │   │   ├── 1.dcm
│   │   │   └── ...
│   ├── train.csv              # Labels
│   └── test_images/
├── models/
│   ├── efficientnet_b4_hybrid/
│   │   └── best_checkpoint.pth
├── src/
│   ├── dataset.py             # Preprocessing & 2.5D Stacking
│   ├── model.py               # EfficientNet + BAM implementation
│   └── train.py               # Training Loop
└── output/                    # Logs & Artifacts
```

## 3. Deployment Checklist

Before deploying this model for inference on new data:

1.  **Check DICOM Consistency:** Ensure input DICOMs have valid `RescaleSlope` and `ImagePositionPatient` tags. The 2.5D stacker relies on correct Z-ordering.
2.  **GPU Memory:** The model uses ~4GB VRAM per batch of 16. For inference on a single image, any modern GPU (T4, P100, RTX 30xx) is sufficient.
3.  **Throughput:**
    *   *Preprocessing:* ~0.05s per slice.
    *   *Inference:* ~0.02s per batch (16 slices).
    *   *Total per Patient (300 slices):* ~2-3 seconds.

---

## 4. Reproducibility Notes
*   **Seed:** Fixed to `42` for all random number generators (numpy, torch, python).
*   **Split:** 5-Fold Cross Validation grouped by `PatientID`. (Do not split slices of the same patient between train/val).
*   **Normalization:** Input images must be normalized to `mean=[0.485, 0.456, 0.406]` and `std=[0.229, 0.224, 0.225]` (ImageNet stats) *after* the bone-windowing and grayscale-to-RGB duplication.
