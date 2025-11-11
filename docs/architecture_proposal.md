# Custom Architecture for Compositional ECT

## Design Principles

1. **Part-Level Permutation Invariance**: DeepSets-style aggregation over parts, not points
2. **ECT-Aware Processing**: Respect the directional/functional nature of ECT
3. **Compositional Inductive Bias**: Architecture should encode that whole ≈ f(parts + context)

## Proposed Architecture

```
Input: {(ECT_i, context_i) for i=1..N parts}
  where ECT_i: (num_thetas, resolution) from your ect.py
  where context_i: extracted features from segment.py
  ↓
Part Encoder (per-part, shared weights)
  - ECT branch: 1D Conv over resolution dim → flatten
    OR: Flatten ECT_i directly to vector
  - Context branch: MLP over [size_fraction, bbox_dims, aspect_ratios, rel_pos, ...]
  - Concatenate → part embedding z_i ∈ R^d
  ↓
Set Aggregation (permutation invariant)
  - Option A: Sum/Mean pooling (baseline)
  - Option B: Attention (Q=global_query, K=V=part embeddings)
  - Output: global embedding g ∈ R^d
  ↓
Composition Decoder
  - MLP: g → predicted whole-object ECT (num_thetas × resolution)
  - Reshape to (num_thetas, resolution)
  ↓
Loss: L2 loss in ECT space (already normalized in [0,1])
  Optional: Add auxiliary losses (e.g., predict num_parts, category)
```

## Why Not Adapt Existing Models?

- **PointNet/PointNet++**: Designed for xyz coordinates, not ECT vectors
- **Transformers**: Overkill for small sets of parts (you filtered to 3 parts); no topological inductive bias
- **Graph Networks**: Your parts don't have inherent graph structure
- **Existing ECT models**: They work on single objects, not compositional part-to-whole

## What to Borrow from Existing Work

1. **DeepSets**: Permutation invariance mechanism
2. **Set Transformer**: If you later scale to variable N or need part-part interactions
3. **PointNet segmentation head**: Inspiration for how to decode from global features

## Training Strategy

1. **Use your existing pipeline**:
   - Load from ShapeNet (shapenet.py with filters)
   - Segment with semantic labels (segment.py)
   - Compute ECTs with global normalization (ect.py)
   - Extract context features (segment.py)

2. **Data augmentation**:
   - Random part orderings (enforce permutation invariance)
   - Random rotations of whole object (ECT should be equivariant)
   - Random subsampling of points within parts

3. **Curriculum learning**:
   - Start with 3-part chairs (you've already filtered this!)
   - Later: 4-5 parts, multiple categories

4. **Evaluation metrics**:
   - L2 reconstruction error in ECT space
   - Correlation with ground truth whole-ECT
   - Ablation: whole-ECT only vs. parts+context

## Key Innovation

The architecture explicitly models: 
**ECT(whole) = Φ(ECT(part₁), ..., ECT(partₙ), context₁, ..., contextₙ)**

This leverages your existing insight that:
- ECT is compositional (topological additivity)
- Context matters (size, position, shape of parts)
- You have ground truth for both parts and whole

## Implementation Notes

- **Input shape**: Variable N parts → pad/mask or use dynamic batching
- **ECT representation**: Already (64, 64) from config → 4096-dim per part
- **Context vector**: ~11-dim from your extract_segment_features()
- **Output shape**: (64, 64) matching whole-object ECT

## Next Steps

1. Implement baseline: MLP(mean(ECT_parts)) → whole-ECT
2. Add context: MLP(mean([ECT_i; context_i])) → whole-ECT  
3. Add attention: Attention(parts) → whole-ECT
4. Compare to naive baseline: sum(ECT_parts) → whole-ECT (should fail due to missing context)
```
