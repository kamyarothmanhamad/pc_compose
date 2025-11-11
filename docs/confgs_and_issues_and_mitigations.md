
### Current Configs 
- semantic clusting 
- no normlaiztion of ECT values 
- global radius covering full shape spatial extent






### Computation Choices and Issues

- which segmentation method should i use? kmeans or semantic? and why? I have observed a phenomena that still i am not sure how normal/bad it's. for a shape like airplane with longtidunal symmetry, having a single semantic for both wings L/R separated while comulatively make one segment might be an issue for ECT learning 

- ECT segment value normalization

- Should we have segment-specific radius or global radius for ECT computations?

- Feature scaling:
If you use these features in a neural network, consider standardizing (mean-zero, unit-variance) during training.

- Part ID: one-hot encoded?
- should i only train on a specific categoris in the dataset? or even the full dataset but a simpler model even than deepseets

- Variable-length handling: Implement padding/masking to handle different part counts in one model
    - Pad to max_parts across categories
    - Use attention masks to ignore padded parts


### mitigatiosn for high loss values
Normalize ECT values

- Divide by number of points per shape (npoints) or by per-shape max ECT value. This makes losses scale-invariant and usually improves optimization.
- After normalizing to [0,1], consider a bounded output activation (e.g., sigmoid) or keep linear and rely on loss; ReLU/Softplus also fine since ECT ≥ 0.

Split disjoint semantic components

- For labels that produce multiple disconnected components (e.g., both wings with same label), split them via DBSCAN to create separate parts. This improves the set representation.

Light model stabilization

- Add LayerNorm on the concatenated [ECT-embed || features] before DeepSets layers. Also standardize the 10-D structural features.
Monitoring

- Report normalized RMSE/MAE (% of range) and visualize reconstructions for random samples to confirm qualitative improvements.

- Re-run with ect_value_normalization='npoints' and split_disconnected=True (for classes like airplane). Expect lower, more meaningful losses and better qualitative reconstructions.

- Consider pool='mean1' or 'mean' after normalization; mean-based equivariant layers sometimes work better with normalized signals.

- Increase ect_embed_dim to 256 if capacity is limiting improvements after epoch ~30.

- Speed: set DataLoader num_workers=4 and pin_memory=True; keep cache_ect=True.

- there might be a bug with my dataset, try the other dataset


Potential Issues
- ECT Scale Mismatch: Are the ECTs normalized properly?
- Masking Bug: Are padded parts incorrectly influencing the max pooling?
- Feature Encoding: Are the 10 structural features too weak compared to 128-dim ECT embeddings?
- Architecture Limitation: DeepSets might not have enough capacity for this task