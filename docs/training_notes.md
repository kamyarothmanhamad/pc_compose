# Training Notes and Analysis

## Initial Results (3-part Chairs, Semantic Segmentation)

### Training Configuration
- **Dataset**: ShapeNet Chairs, filtered to exactly 3 parts
- **Samples**: 1888 train, 333 val
- **Architecture**: Mean aggregation baseline
- **ECT**: 64 directions × 64 resolution, normalized to [0,1]
- **Context features**: 10D (size, bbox, aspect ratios, position, volume)

### Epoch 1-4 Results
```
Epoch 1: Train=0.3374, Val=0.0536
Epoch 2: Train=0.0068, Val=0.0029
Epoch 3: Train=0.0015, Val=0.0013
Epoch 4: Train=0.0013, Val=0.0012
```

### Key Observations

1. **Rapid Convergence** (~4 epochs to <0.002 MSE)
   - Suggests strong compositional structure in ECT
   - Simple mean aggregation is sufficient for fixed 3-part shapes
   
2. **Excellent Generalization**
   - Val loss < Train loss at epoch 4
   - No signs of overfitting with current architecture
   
3. **Loss Magnitude**
   - Final MSE ~0.001 in normalized [0,1] ECT space
   - Equivalent to ~3% RMSE per entry
   - For 64×64=4096 values, this is quite good!

### Interpretation

✓ **Core hypothesis validated**: Part ECTs + context → Whole ECT is learnable

The compositional rule appears to be:
- Mostly linear (mean works well)
- Context-dependent (size/position matter)
- Stable across validation set

### Next Steps

1. **Evaluate reconstruction quality**:
   - Visualize predicted vs ground truth ECTs
   - Compute correlation metrics (not just MSE)
   - Check per-direction errors

2. **Ablation studies**:
   - ECT-only (no context): Does it fail?
   - Context-only (no part ECTs): How bad is it?
   - Sum vs Mean vs Max aggregation
   - Attention vs simple pooling

3. **Stress tests**:
   - Train on 3 parts, test on 4 parts
   - Multiple categories (generalize beyond chairs)
   - Different segmentation strategies (kmeans vs semantic)

4. **Baseline comparisons**:
   - Naive sum: `ECT_pred = sum(ECT_parts)`
   - Weighted sum: `ECT_pred = Σ w_i * ECT_part_i` where w_i = size_fraction
   
5. **Architecture improvements** (if needed):
   - Attention mechanism (probably overkill for 3 parts)
   - Residual connections
   - Part-pair interactions (graph network)

### Questions to Answer

- [ ] Why does it converge so fast? Is the problem too easy?
- [ ] What is the model actually learning? (Visualize embeddings)
- [ ] How does performance degrade with more parts?
- [ ] Can we predict ECT for *unseen compositions* of known parts?

### Hypotheses for Fast Convergence

1. **ECT linearity**: ECT might be approximately additive for disjoint unions
   → Model just learns weighted combination + correction term
   
2. **Strong inductive bias**: Mean pooling + context is close to optimal
   → Little room for improvement, hence fast convergence
   
3. **Dataset simplicity**: 3-part chairs are relatively uniform
   → More complex shapes (lamps, airplanes) might be harder

### Potential Issues (To Monitor)

- ⚠️ May be **memorizing** rather than generalizing compositional rules
- ⚠️ Validation set too similar to train (same category, same # parts)
- ⚠️ Need harder test: predict on novel part arrangements

---

**Date**: 2025
**Researcher**: Kamyar
```
