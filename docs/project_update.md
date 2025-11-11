# Compositional ECT Learning - Project Update

**Date:** [Current Date]  
**From:** Kamyar  
**To:** [Professor Name], [Student Name]

---

## 1. Executive Summary

I've implemented the core data processing pipeline for our compositional ECT learning project. The system can now:

1. ✅ Load and filter ShapeNet point clouds by category and number of parts
2. ✅ Segment point clouds (semantic or k-means)
3. ✅ Compute ECT for whole objects and individual parts with consistent normalization
4. ✅ Extract structural features for each part
5. ✅ Package everything into PyTorch datasets ready for model training

**Current Status:** Data pipeline complete and tested. Ready to discuss modeling approach and next steps.

---

## 2. Project Overview

### 2.1 Core Idea

We model 3D shapes as compositions of parts. For each shape:
- **Input:** Part ECTs + structural features (size, position, shape descriptors)
- **Output:** Whole-object ECT
- **Learning:** Train a permutation-invariant network to compose part representations

This provides:
- **Interpretability:** Explicit part-level reasoning
- **Robustness:** Topological features via ECT
- **Compositionality:** Understanding how parts relate to wholes

### 2.2 Mathematical Framework

For a shape $S$ composed of parts $\{P_1, P_2, \ldots, P_k\}$:

$$\text{ECT}(S) = f_{\theta}\left(\{\text{ECT}(P_i), \mathbf{c}_i\}_{i=1}^k\right)$$

Where:
- $\text{ECT}(P_i)$: ECT of part $i$ (shape: `num_thetas × resolution`)
- $\mathbf{c}_i$: Structural context features for part $i$
- $f_{\theta}$: Permutation-invariant composition network

---

## 3. Implementation Details

### 3.1 Data Pipeline Architecture

```
ShapeNet Point Cloud
        ↓
[Segmentation] → {Part 1, Part 2, ..., Part k}
        ↓
[ECT Computation] → Part ECTs with global normalization
        ↓
[Feature Extraction] → Structural features per part
        ↓
PyTorch Dataset → Ready for training
```

### 3.2 Key Design Choices

#### **Choice 1: Consistent ECT Normalization**

**Decision:** Use global radius and maximum from whole-object ECT for all parts.

**Rationale:**
- Ensures parts and whole share same coordinate system
- Maintains relative magnitude information across parts
- Critical for learning additive/compositional relationships

**Implementation:**
```python
# 1. Compute global radius from whole object
radius = compute_global_ect_radius(whole_pc, directions)

# 2. Compute whole ECT to get global maximum
whole_ect = compute_ect(whole_pc, directions, radius)
global_max = whole_ect.max()

# 3. Use same radius and max for all parts
part_ect = compute_ect(part_pc, directions, radius, global_max=global_max)
```

**Question for you:** Does this normalization strategy align with your understanding of ECT composition? Should we explore alternative normalization schemes?

---

#### **Choice 2: Structural Feature Set**

**Decision:** Extract normalized, geometric features for each part:

| Feature | Dimensionality | Range | Purpose |
|---------|----------------|-------|---------|
| Size fraction | Scalar | [0, 1] | Relative part size |
| Normalized bbox dims | 3D | [0, 1] | Shape extent |
| Aspect ratios | 2D | [0, 1] | Shape descriptor (rotation-invariant) |
| Relative position | 3D | [-1, 1] | Spatial relationship to whole |
| Volume fraction | Scalar | [0, 1] | Spatial occupancy |
| Part ID | Integer | Varies | Semantic label (for one-hot encoding) |

**Rationale:**
- All features normalized → easier learning
- Mix of size, shape, and position → rich context
- Aspect ratios are rotation-invariant → better generalization
- Part ID optional → can test semantic vs. geometry-only

**Question for you:** Are these the right features? Should we add surface area, compactness, or other geometric properties?

---

#### **Choice 3: Dataset Filtering**

**Decision:** Support filtering by category AND number of parts.

**Why this matters:**
- ShapeNet objects have variable part counts (e.g., chairs: 2-6 parts)
- Fixed part count simplifies initial model design
- Category filtering enables controlled experiments

**Current config:**
```yaml
dataset:
  category_filter: Chair
  num_parts_filter: 3  # Only chairs with exactly 3 parts
```

**Results:**
- Chair dataset: 1,544 → 618 samples (3-part only)
- Consistent tensor shapes → easier batching

**Question for you:** Should we start with fixed-part models or implement variable-part handling from the start? (The latter requires padding/masking.)

---

#### **Choice 4: ECT Configuration**

**Current settings:**
```yaml
ect:
  num_thetas: 64      # Number of directions
  resolution: 64       # Number of height thresholds
  normalize: true      # Apply normalization
```

**Resulting shapes:**
- Part ECT: `(num_parts, 64, 64)`
- Whole ECT: `(64, 64)`

**Question for you:** Are these ECT parameters appropriate? The original DECT paper used 32-64 directions. Should we run ablations on resolution?

---

### 3.3 Code Organization

```
pc_compose/src/
├── config.yaml          # Central configuration
├── shapenet.py          # Dataset loading & filtering
├── segment.py           # Point cloud segmentation
├── ect.py               # ECT computation
├── dataset.py           # PyTorch Dataset (main pipeline)
├── export_filtered_dataset.py  # Export to JSON (NEW)
└── docs/
    ├── summary.md       # Project overview
    └── project_update.md  # This document
```

**All modules have:**
- ✅ Comprehensive docstrings
- ✅ Type hints
- ✅ Standalone test code (`if __name__ == "__main__"`)
- ✅ Verbose logging for debugging

---

## 4. Current Results & Validation

### 4.1 Dataset Statistics

**Chairs with 3 parts (current focus):**
- Train: 618 samples
- Test: [Need to check]
- Val: [Need to check]

**Sample output:**
```
Part ECTs shape: (3, 64, 64)
Whole ECT shape: (64, 64)
ECT value ranges: [0.0, 1.0] (normalized)
```

### 4.2 Validation Checks

✅ **ECT Sanity Checks:**
- Whole ECT max = 1.0 after normalization
- Part ECTs ≤ 1.0 (bounded by whole max)
- Non-negative values (ECTs are cumulative)

✅ **Feature Sanity Checks:**
- Size fractions sum ≈ 1.0 (with some overlap)
- Bbox dimensions in [0, 1]
- Aspect ratios in [0, 1]

✅ **Consistency Checks:**
- Multiple loads of same sample → consistent results
- Filtering works correctly (verified part counts)

---

## 5. Questions for Discussion

### 5.1 Modeling Approach

**Question 1:** What architecture should we use for the composition network $f_{\theta}$?

**Options:**
1. **Set Transformer** (Vaswani et al.)
   - Pros: True permutation invariance, attention mechanisms
   - Cons: More parameters, requires careful implementation

2. **DeepSets** (Zaheer et al.)
   - Pros: Simple, proven, lightweight
   - Cons: Less expressive than attention

3. **PointNet-style** (Qi et al.)
   - Pros: Well-tested for 3D, can borrow from existing work
   - Cons: May be overkill for ECT features (not raw points)

**My initial thought:** Start with DeepSets for simplicity, then upgrade to Set Transformer if needed.

**Your thoughts?**

---

**Question 2:** How should we handle the structural features?

**Option A:** Concatenate with ECT
```python
# Per-part: [ECT (64×64) + features (10D)]
part_repr = concat(flatten(part_ect), part_features)
```

**Option B:** Separate feature encoding
```python
# Encode features separately, then combine
ect_encoding = ECT_encoder(part_ect)
feature_encoding = MLP(part_features)
part_repr = concat(ect_encoding, feature_encoding)
```

**My preference:** Option B (separate encoding) → more flexible and interpretable.

**Your thoughts?**

---

**Question 3:** Should we include auxiliary losses?

Potential losses:
1. **Main:** ECT reconstruction (MSE/L1 between predicted and true whole ECT)
2. **Auxiliary:** Part size prediction (predict size_fraction from ECT)
3. **Auxiliary:** Part position prediction (predict relative_position from ECT)

**Rationale:** Auxiliary losses could help learn better part representations.

**Your thoughts?**

---

### 5.2 Experimental Design

**Question 4:** What experiments should we run first?

**Proposed sequence:**
1. **Baseline:** Single-category, fixed parts (Chair, 3 parts)
   - Verify model can learn composition
   - Ablate features, architecture choices

2. **Generalization:** Test on other categories with 3 parts
   - Does model transfer across categories?

3. **Variable parts:** Multi-category with variable part counts
   - Implement padding/masking
   - Test true compositionality

**Does this make sense?**

---

**Question 5:** What evaluation metrics should we use?

**Proposed:**
1. **ECT Reconstruction Error:**
   - L1 distance: $\|\text{ECT}_{\text{pred}} - \text{ECT}_{\text{true}}\|_1$
   - L2 distance: $\|\text{ECT}_{\text{pred}} - \text{ECT}_{\text{true}}\|_2$
   - Cosine similarity: $\cos(\text{ECT}_{\text{pred}}, \text{ECT}_{\text{true}})$

2. **Perceptual Metrics:**
   - Can we visualize the reconstructed ECT?
   - Does it preserve topological features?

3. **Downstream Tasks** (future):
   - Use learned representations for shape retrieval
   - Part-level correspondence matching

**Other metrics to consider?**

---

### 5.3 Technical Questions

**Question 6:** Should we use the filtered JSON export?

I implemented `export_filtered_dataset.py` to save filtered sample lists to JSON files matching ShapeNet's format. This allows:
- ✅ Reproducible train/test splits
- ✅ Faster dataset initialization (no re-filtering)
- ✅ Easy sharing of filtered datasets

**Should we use this for our experiments?** Or is on-the-fly filtering sufficient?

---

**Question 7:** How should we handle data augmentation?

**Options:**
- Rotation augmentation (on point clouds before ECT)
- Part permutation (shuffle part order during training)
- Part dropout (randomly drop some parts)
- Noise injection (add noise to ECTs or features)

**My thought:** Part permutation is essential (tests invariance). Others are optional.

**Your thoughts?**

---

## 6. Next Steps

### 6.1 Immediate Tasks (This Week)

1. **Model Implementation:**
   - [ ] Implement composition network (based on your feedback)
   - [ ] Define loss functions
   - [ ] Set up training loop

2. **Baseline Experiment:**
   - [ ] Train on Chair/3-part dataset
   - [ ] Evaluate ECT reconstruction quality
   - [ ] Visualize results

3. **Code Review:**
   - [ ] Review current implementation
   - [ ] Suggest improvements/corrections
   - [ ] Align on coding standards

### 6.2 Short-term Goals (Next 2 Weeks)

1. **Ablation Studies:**
   - Feature importance
   - Architecture variations
   - ECT parameter sensitivity

2. **Multi-category:**
   - Extend to other 3-part categories
   - Test generalization

3. **Documentation:**
   - Write up initial results
   - Prepare figures for discussion

### 6.3 Medium-term Goals (Next Month)

1. **Variable Parts:**
   - Implement padding/masking
   - Train on mixed categories

2. **Downstream Tasks:**
   - Shape retrieval using learned representations
   - Part correspondence matching

3. **Paper Draft:**
   - Begin writing methods section
   - Plan experiments for full paper

---

## 7. How to Get Started

### 7.1 Quick Start Guide

```bash
# 1. Navigate to project
cd /home/kamyar/phd_research/project_codebases/ECT/pc_compose/src

# 2. Test the pipeline
python dataset.py  # Tests full pipeline

# 3. Inspect a sample
python -c "
from dataset import ECTCompositionDataset
ds = ECTCompositionDataset(split='train', use_cache=False)
sample = ds[0]
print(f'Part ECTs: {sample[\"part_ects\"].shape}')
print(f'Whole ECT: {sample[\"whole_ect\"].shape}')
print(f'Features: {list(sample[\"part_features\"][0].keys())}')
"
```

### 7.2 Configuration

Edit `config.yaml` to change:
- Category filter
- Number of parts
- ECT parameters
- Device (CPU/GPU)

### 7.3 Caching

```python
# Precompute and cache ECTs for faster training
from dataset import ECTCompositionDataset
ds = ECTCompositionDataset(split='train', use_cache=True)
ds.precompute_cache()  # Takes ~5-10 min for 600 samples
```

---

## 8. Request for Feedback

### 8.1 Critical Review

**Please review:**
1. ✅ **Normalization strategy** (Section 3.2, Choice 1)
2. ✅ **Feature set** (Section 3.2, Choice 2)
3. ✅ **Dataset filtering** (Section 3.2, Choice 3)
4. ✅ **ECT parameters** (Section 3.2, Choice 4)

**Questions:**
- Are there obvious issues or improvements?
- Does the math/approach align with your understanding?

### 8.2 Direction Setting

**Please advise on:**
1. **Architecture choice** (Question 1)
2. **Feature encoding** (Question 2)
3. **Loss functions** (Question 3)
4. **Experimental sequence** (Question 4)
5. **Evaluation metrics** (Question 5)

### 8.3 Collaboration

**How can I help you?**
- Share specific code snippets for review?
- Prepare a code walkthrough meeting?
- Run specific experiments/ablations?
- Write up technical details for paper?

**How would you like to collaborate?**
- Weekly sync meetings?
- Async code reviews on GitHub?
- Shared experiment tracking (Weights & Biases)?

---

## 9. Appendices

### A. Sample Output

```python
Sample 0 details:
  Category: Chair
  Number of parts: 3
  Part ECTs shape: torch.Size([3, 64, 64])
  Whole ECT shape: torch.Size([64, 64])
  Part ECT range: [0.0000, 0.9856]
  Whole ECT range: [0.0000, 1.0000]
  
Features for part 0:
  size_fraction: 0.3125
  normalized_bbox_dims: [0.456 0.892 0.712] (shape: (3,))
  aspect_ratios: [0.798 0.623] (shape: (2,))
  relative_position: [0.123 -0.456 0.089] (shape: (3,))
  volume_fraction: 0.2567
  part_id: 0
```

### B. References

1. Curry et al. (2022). "The Euler Characteristic Transform"
2. Zaheer et al. (2017). "Deep Sets"
3. Vaswani et al. (2017). "Attention is All You Need"
4. Qi et al. (2017). "PointNet"
5. Chang et al. (2015). "ShapeNet"

---

## Contact

- **Kamyar:** [your email]
- **Code:** `/home/kamyar/phd_research/project_codebases/ECT/pc_compose/`
- **Docs:** `pc_compose/docs/`

---

**Looking forward to your feedback!**
