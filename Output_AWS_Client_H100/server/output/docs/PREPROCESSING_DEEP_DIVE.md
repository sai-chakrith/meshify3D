# Preprocessing & Implementation Deep Dive

This document serves as the technical specification for the preprocessing subsystem and the custom model components. It provides the mathematical and algorithmic details required to reproduce the pipeline.

## 1. Preprocessing Specifications

### 1.1 DICOM to Hounsfield Units (HU)
DICOM images store raw pixel intensities that must be converted to physical Hounsfield Units using metadata tags `RescaleSlope` ($m$) and `RescaleIntercept` ($b$). 

**Formula:**
$$HU(x, y) = m \cdot I(x, y) + b$$

**Implementation Logic:**
1.  Load DICOM header.
2.  Extract pixel array $I$.
3.  Apply linear transformation.
4.  **Correction:** If $m \ne 1$, conversion is mandatory. If `PixelRepresentation` is 1 (signed), values are typically already correct, but the transform ensures alignment.

### 1.2 Windowing (The "Bone Window")
To isolate spinal fractures, we must discard soft tissue information.

**Parameters:**
*   Window Center ($WL$): 400
*   Window Width ($WW$): 1800

**Boundaries:**
*   $Lower = WL - (WW / 2) = 400 - 900 = -500$
*   $Upper = WL + (WW / 2) = 400 + 900 = 1300$

**Clamping Function:**
$$ 
Val_{windowed} = \begin{cases} 
0 & \text{if } HU < -500 \\
1 & \text{if } HU > 1300 \\
\frac{HU - (-500)}{1800} & \text{otherwise}
\end{cases} 
$$

### 1.3 2.5D Stack Generation Algorithm
Handling the "edge cases" (first and last slices) is critical to prevent index out-of-bounds errors while maintaining channel consistency.

**Algorithm:**
```python
def get_2_5d_stack(volume, z_index):
    """
    Args:
        volume: 3D numpy array [Z, H, W]
        z_index: Target slice index
    Returns:
        stack: 3-channel array [H, W, 3]
    """
    max_z = volume.shape[0] - 1
    
    # Slice Selection
    slice_prev = volume[max(0, z_index - 1)]      # Clamps to 0 if z=0
    slice_curr = volume[z_index]
    slice_next = volume[min(max_z, z_index + 1)]  # Clamps to max_z if z=end
    
    # Stack Channels
    # Ch 0: Superior (z-1)
    # Ch 1: Target (z)
    # Ch 2: Inferior (z+1)
    stack = np.stack([slice_prev, slice_curr, slice_next], axis=-1)
    
    return stack
```

---

## 2. Attention Module Implementation (BAM)

The **Block Attention Module** is inserted after the Batch Normalization layers of the specific EfficientNet blocks.

### 2.1 Channel Attention Branch
Focuses on "what" features are important.

**Architecture:**
1.  **Input:** Feature Map $F \in \mathbb{R}^{C \times H \times W}$
2.  **Global Avg Pool:** $\mathbb{R}^{C \times 1 \times 1}$
3.  **MLP:**
    *   Linear $C \to C/16$
    *   ReLU
    *   Linear $C/16 \to C$
4.  **Batch Norm** (Scaling factor)

### 2.2 Spatial Attention Branch
Focuses on "where" the features are.

**Architecture:**
1.  **Input:** Feature Map $F \in \mathbb{R}^{C \times H \times W}$
2.  **1x1 Conv:** Reduce channels $C \to C/R$ (e.g., reduce to 1/8th C).
3.  **3x3 Dilated Conv (D=4):** Captures wider context (fracture lines often span pixels).
4.  **3x3 Dilated Conv (D=4):** Further aggregation.
5.  **1x1 Conv:** Project back to $1 \times H \times W$.

### 2.3 Combination Logic
$$M(F) = \sigma(M_c(F) + M_s(F))$$
$$F_{out} = F \cdot (1 + M(F))$$

*Note: We use residual attention ($1 + M$) to preserve the original feature gradient flow.*

---

## 3. Advanced Loss Formulation

We employ a composite loss function that combines classification accuracy with geometric embedding quality.

### 3.1 Supervised Contrastive Loss (SupCon)
Standard Cross-Entropy separates classes but doesn't guarantee compact clusters. SupCon pulls features of the same class together.

**Projection Head:**
To avoid destroying information in the main backbone, SupCon is applied to a projection head $P(\cdot)$ mapping features $F \to z \in \mathbb{R}^{128}$.

**Formula:**
For a batch of $N$ images, let $z_i$ be the normalized embedding of image $i$.
$$L_{SupCon} = \sum_{i \in I} \frac{-1}{|P(i)|} \sum_{p \in P(i)} \log \frac{\exp(z_i \cdot z_p / \tau)}{\sum_{a \in A(i)} \exp(z_i \cdot z_a / \tau)}$$

*   $P(i)$: Set of indices of all positives (images of same class as $i$) in the batch.
*   $A(i)$: Set of all indices except $i$.
*   $\tau$: Temperature parameter (set to 0.07).

**Effect:** This ensures that "C1 Fractures" form a tight cluster in feature space, distinct from "C2 Fractures" or "Normal C1".

### 3.2 Classification Loss (Weighted BCE)
Applied to the classification head output.

**Weights ($w_c$):**
Calculated inversely proportional to class frequency $N_c$.
$$w_c = \ln\left(\frac{N_{total}}{N_c}\right)$$

**Loss Formula:**
$$L_{WBCE} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{c \in Classes} [w_c \cdot y_{i,c} \cdot \log(\hat{y}_{i,c}) + (1 - y_{i,c}) \cdot \log(1 - \hat{y}_{i,c})]$$

### 3.3 Total Optimization Target
$$L_{total} = L_{WBCE} + \lambda_{con} \cdot L_{SupCon}$$
*   $\lambda_{con}$: 0.1 (Scales the auxiliary loss to be a regularizer).

---

## 4. Hardware & Optimization Specs

*   **Mixed Precision (FP16):** Enabled via `torch.cuda.amp` to reduce VRAM usage by ~40%, allowing larger batch sizes.
*   **Gradient Accumulation:** 
    *   *Target Batch Size:* 64
    *   *Micro Batch Size:* 16
    *   *Accumulation Steps:* 4
    *   *Effect:* Simulates stable gradients of batch 64 on consumer GPU memory.
*   **Dataloader Optimization:**
    *   `num_workers`: 8
    *   `pin_memory`: True
    *   `prefetch_factor`: 2

---

## 5. Model Explainability & Visualization

To verify the "Black Box" predictions, we employ Gradient-weighted Class Activation Mapping (Grad-CAM).

### 5.1 Grad-CAM Logic
We wish to see which pixels in the feature map $A^k$ (of the last convolutional layer) influenced the class score $y^c$.

1.  **Gradient Calculation:** Compute gradients of the score $y^c$ with respect to feature maps $A^k$.
    $$\alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{ij}^k}$$
    *($\alpha_k^c$ represents the "importance" of feature map $k$ for class $c$)*

2.  **Weighted Combination:**
    $$L_{Grad-CAM}^c = ReLU\left(\sum_k \alpha_k^c A^k\right)$$
    *ReLU is applied because we are only interested in features that have a positive influence on the class of interest.*

3.  **Usage:** The heatmap is upsampled to 512x512 and overlaid on the original CT slice. This confirms if the model is looking at the vertebral body (correct) or background artifacts (incorrect).
