# RSNA Cervical Spine Fracture Detection Pipeline

This repository contains the complete documentation and artifact analysis for the High-Performance Cervical Spine Fracture Detection model (Acc: 97.6%).

## Documentation Index

The technical documentation is split into three detailed modules:

### 1. [High-Level Pipeline & Architecture](./PIPELINE.md)
*   **Executive Summary:** Project goals and key results.
*   **Model Comparison:** Baseline (2.5D) vs. Hybrid Attention + Contrastive Learning.
*   **Results:** Detailed performance metrics (F1-scores, Accuracy) per vertebrae.
*   **Visualizations:** References to plots and Grad-CAM heatmaps.

### 2. [Deep Dive: Preprocessing & Math](./PREPROCESSING_DEEP_DIVE.md)
*   **DICOM Math:** Hounsfield Unit conversion and Windowing formulas.
*   **2.5D Logic:** The "Sandwich" stacking algorithm.
*   **Advanced Modules:** Block Attention Module (BAM) & Contrastive Loss formulations.
*   **Explainability:** Gradient-weighted Class Activation Mapping (Grad-CAM) logic.

### 3. [Inference & Deployment](./INFERENCE_AND_DEPLOYMENT.md)
*   **Inference Logic:** Aggregating slice probabilities via TTA (Test Time Augmentation) and Weighted Top-K.
*   **Production Setup:** Directory structures and dependency requirements.
*   **Reproducibility:** Seed and normalization details.

---

## Quick Result Summary

| Model | Patient Accuracy | Rare Class Recovery (C1 F1) |
| :--- | :--- | :--- |
| **EfficientNet-B4 Hybrid** | **97.60%** | **0.8421** |
| EfficientNet-B4 Baseline | 91.30% | 0.5502 |

*See `PIPELINE.md` for full breakdown.*
