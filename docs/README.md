# Compositional Point Cloud Representation via ECT Decomposition

## Core Idea (Credit: Initial idea from collaborator)

The fundamental insight is that point clouds can be understood as the **union of their parts**, and this compositional structure can be captured mathematically through the Euler Characteristic Transform (ECT).

### Forward Direction: Decomposition
Given a point cloud **P**, we can:
1. Segment it into parts: **P = P₁ ∪ P₂ ∪ ... ∪ Pₙ**
2. Compute ECT for each segment: **ECT(P₁), ECT(P₂), ..., ECT(Pₙ)**
3. Compute ECT for the whole: **ECT(P)**

### Key Mathematical Property
**ECT is additive over disjoint unions:**

```
ECT(P) ≈ ECT(P₁) + ECT(P₂) + ... + ECT(Pₙ)
```

This means the whole-object ECT can be approximately reconstructed by summing the part ECTs.

### Reverse Direction: Composition (Our Goal)
**Can we learn to do this reconstruction with a neural network?**

Instead of simple summation, we want to learn:
```
ECT(P) ≈ f(ECT(P₁), ECT(P₂), ..., ECT(Pₙ), context)
```

where `f` is a learned composition function that considers:
- Part ECTs (geometric/topological features)
- Part relationships (spatial, semantic)
- Global context

## Why This Matters

### 1. Compositional Understanding
- Objects are naturally compositional (e.g., chair = seat + legs + back)
- Learning part-based representations may be more interpretable and robust
- Enables part-level reasoning and manipulation

### 2. Mathematical Interpretability
- ECT has strong theoretical foundations in topology
- Additivity property provides a clear learning target
- Can verify if learned composition respects mathematical constraints

### 3. Practical Benefits
- **Part-aware representations**: Better for shape analysis, retrieval, and generation
- **Efficient processing**: Can process parts in parallel or hierarchically
- **Transfer learning**: Parts learned on one dataset may transfer to others
- **Robustness**: Missing or occluded parts don't break the whole representation

## Current Implementation

### Pipeline Overview

```
┌─────────────────┐
│  Point Cloud P  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Segmentation   │  (semantic, kmeans, spatial grid, etc.)
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│  P₁, P₂, ..., Pₙ (Part Point Clouds)   │
└────────┬────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────┐
│  For each part Pᵢ:                               │
│    - Compute ECT(Pᵢ)          [64 × 64 matrix]  │
│    - Extract features:                           │
│        • Size fraction        [scalar]           │
│        • Normalized bbox      [3D vector]        │
│        • Aspect ratios        [2D vector]        │
│        • Relative position    [3D vector]        │
│        • Volume fraction      [scalar]           │
│        • Part ID              [integer/one-hot]  │
└────────┬─────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────┐
│  Composition Network (TODO)                  │
│                                              │
│  Input:  {(ECT(Pᵢ), features(Pᵢ)) for all i}│
│  Output: Reconstructed ECT(P)                │
└────────┬────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────┐
│  Loss = ||ECT_pred(P) - ECT_true(P)||²     │
└─────────────────────────────────────────────┘
```

### What We Have So Far

✅ **Data Loading & Preprocessing** (`pc_segmentor.py`)
- Load ShapeNet and S3DIS datasets
- Normalize point clouds to unit sphere
- Support for multiple sample indices

✅ **Segmentation Strategies** (`pc_segmentor.py`)
- **Semantic**: Ground-truth part labels
- **K-means**: Geometric clustering
- **Spatial grid**: Voxel-based partitioning
- **Random**: Baseline for comparison

✅ **Feature Extraction** (`utils.py`)
- Compute ECT for each segment (via external `dect` library)
- Extract normalized structural features:
  - Size and volume fractions
  - Bounding box dimensions (normalized)
  - Aspect ratios (shape descriptors)
  - Relative spatial position
  - Part semantic ID

✅ **Verification** (`main.py`)
- Example pipeline demonstrating full flow
- Normalization checks
- ECT computation for parts and whole

### What We Need to Build

🚧 **Composition Network Architecture**
Options to explore:
- **Set Transformer**: Permutation-invariant aggregation over parts
- **Graph Neural Network**: Encode part relationships as graph
- **Attention Mechanism**: Learn importance weights for parts
- **Hierarchical Composition**: Multi-level part decomposition

🚧 **Training Pipeline**
- **Loss function**: MSE between predicted and true ECT
- **Regularization**: Encourage sparsity, smoothness
- **Constraints**: Enforce mathematical properties (e.g., non-negativity)

🚧 **Evaluation**
- **Reconstruction error**: How well can we predict ECT(P)?
- **Downstream tasks**: Classification, retrieval using composed ECTs
- **Ablation studies**: Which features/segments matter most?

## Research Questions

1. **Can we learn to compose ECTs from parts?**
   - How close can we get to the true ECT(P)?
   - Does additivity hold approximately in learned space?

2. **Which segmentation strategy works best?**
   - Semantic (ground truth) vs. geometric (kmeans, grid)
   - Can we learn optimal segmentation end-to-end?

3. **What features are most important?**
   - ECT alone vs. ECT + structural features
   - Importance of spatial relationships vs. geometry

4. **Does this improve 3D understanding?**
   - Better classification/retrieval than holistic methods?
   - More interpretable representations?
   - Better generalization across datasets?

5. **Can we leverage the mathematical structure?**
   - Use additivity as inductive bias
   - Enforce topological constraints during training

## File Structure

```
pc_compose/
├── README.md                # This file
├── pc_segmentor.py          # Dataset loading, segmentation, normalization
├── utils.py                 # Feature extraction utilities
├── main.py                  # Example pipeline and verification
├── composition_net.py       # (TODO) Neural network architectures
├── train.py                 # (TODO) Training loop
└── evaluate.py              # (TODO) Evaluation metrics
```

## Example Usage

```python
from pc_segmentor import load_and_segment_point_cloud
from utils import extract_segment_features
from dect.ect import compute_ect
from dect.directions import generate_uniform_directions

# 1. Load and segment point cloud
pc, segments, seg_ids, labels = load_and_segment_point_cloud(
    dataset_name='shapenet',
    segmentation_strategy='semantic',
    sample_idx=0,
    normalize=True
)

# 2. Compute ECT for whole point cloud (ground truth)
directions = generate_uniform_directions(num_thetas=64, d=3)
ect_whole = compute_ect(pc[:, :3], directions, resolution=64)

# 3. Compute ECT and features for each segment
part_ects = []
part_features = []

for i, segment in enumerate(segments):
    # Compute part ECT
    ect_part = compute_ect(segment[:, :3], directions, resolution=64)
    part_ects.append(ect_part)
    
    # Extract structural features
    features = extract_segment_features(segment, pc, seg_ids[i])
    part_features.append(features)

# 4. TODO: Feed to composition network
# ect_predicted = composition_net(part_ects, part_features)
# loss = mse_loss(ect_predicted, ect_whole)
```

## Next Steps

1. **Implement composition network architectures**
   - Start with simple: MLP on concatenated features
   - Progress to: Set Transformer, GNN

2. **Set up training pipeline**
   - DataLoader for batched processing
   - Training loop with ECT reconstruction loss
   - Validation and checkpointing

3. **Evaluation framework**
   - Reconstruction metrics (MSE, MAE)
   - Visualization of predicted vs. true ECTs
   - Downstream task performance

4. **Experiments**
   - Ablation: ECT-only vs. ECT+features
   - Segmentation comparison: semantic vs. geometric
   - Cross-dataset transfer: ShapeNet → S3DIS

5. **Analysis**
   - Which parts contribute most to reconstruction?
   - Does learned composition respect additivity?
   - Are learned representations interpretable?

## Acknowledgments

Initial idea and mathematical insight provided by collaborator. Implementation and extension by the current team.

## References

- **ECT Theory**: Turner et al., "Euler Characteristic Transform"
- **Compositional Learning**: Andreas et al., "Neural Module Networks"
- **Set Functions**: Zaheer et al., "Deep Sets"
- **Point Cloud Learning**: Qi et al., "PointNet/PointNet++"
