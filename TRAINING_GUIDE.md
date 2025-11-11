# Training Pipeline Guide for Compositional ECT Learning

## Overview

You have successfully modularized your data processing pipeline into standalone, tested components:
- `shapenet.py` - Dataset loading
- `segment.py` - Point cloud segmentation and feature extraction
- `ect.py` - ECT computation
- `dataset.py` - Full compositional dataset class

This guide explains standard practices for organizing these components into a training pipeline.

---

## Standard ML Project Structure

### Recommended Directory Layout

```
ECT/pc_compose/
├── src/
│   ├── config.yaml              # Configuration file
│   ├── shapenet.py              # Dataset loader (✓ tested)
│   ├── segment.py               # Segmentation (✓ tested)
│   ├── ect.py                   # ECT computation (✓ tested)
│   ├── dataset.py               # Compositional dataset (✓ tested)
│   ├── model.py                 # [TO CREATE] Model architecture
│   ├── train.py                 # [TO CREATE] Training script
│   └── evaluate.py              # [TO CREATE] Evaluation script
├── tests/
│   ├── test_shapenet_loader.py  # (✓ exists)
│   ├── test_segment.py          # [OPTIONAL] Additional tests
│   └── test_ect.py              # [OPTIONAL] Additional tests
├── notebooks/
│   ├── explore_data.ipynb       # [OPTIONAL] Data exploration
│   └── visualize_results.ipynb  # [OPTIONAL] Results visualization
├── configs/
│   ├── base_config.yaml         # Base configuration
│   ├── experiment_1.yaml        # Experiment-specific configs
│   └── experiment_2.yaml
├── checkpoints/                 # [AUTO-CREATED] Model checkpoints
├── logs/                        # [AUTO-CREATED] Training logs
├── results/                     # [AUTO-CREATED] Evaluation results
└── utils.py                     # (✓ exists) Utility functions
```

---

## Standard Training Pipeline Components

### 1. **Configuration Management**

**Best Practice**: Separate configuration from code using YAML/JSON files.

Your current `config.yaml` is a good start. Consider:

- **Base config**: Common settings (dataset paths, device, etc.)
- **Experiment configs**: Specific hyperparameters for each run
- **Config hierarchy**: Experiment configs inherit from base config

**Tools to consider**:
- `hydra` - Advanced configuration management (used in research)
- `argparse` - Command-line argument parsing
- Simple YAML loading (what you have now)

---

### 2. **Model Definition** (`model.py`)

**Standard structure**:
```python
class CompositionalECTModel(nn.Module):
    def __init__(self, config):
        # Initialize model architecture
        pass
    
    def forward(self, part_ects, part_features, masks):
        # Forward pass
        return predicted_whole_ect
```

**What you need to decide**:
- Model architecture (Transformer, Set networks, GNN, etc.)
- Input format (matches your dataset output)
- Output format (predicted whole-object ECT)
- Loss function (MSE, L1, custom ECT loss, etc.)

---

### 3. **Training Script** (`train.py`)

**Standard training loop structure**:

```
1. Load configuration
2. Initialize dataset and dataloader
3. Initialize model
4. Initialize optimizer and scheduler
5. Setup logging (TensorBoard, Weights & Biases, etc.)
6. Training loop:
   - For each epoch:
     - For each batch:
       - Forward pass
       - Compute loss
       - Backward pass
       - Update weights
     - Validation
     - Save checkpoints
     - Log metrics
```

**Key decisions**:
- Batch size
- Learning rate and scheduler
- Number of epochs
- Validation frequency
- Checkpoint saving strategy

---

### 4. **Data Loading Strategy**

You already have `CompositionalECTDataset` and `collate_compositional_batch`.

**Standard PyTorch DataLoader setup**:
```python
from torch.utils.data import DataLoader

train_dataset = CompositionalECTDataset(split='train', ...)
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4,
    collate_fn=collate_compositional_batch,
    pin_memory=True  # For GPU training
)
```

**Considerations**:
- `num_workers`: Parallel data loading (4-8 typical)
- `pin_memory`: Faster GPU transfer
- `persistent_workers`: Keep workers alive between epochs
- Caching strategy (you have `cache_ect=True`)

---

### 5. **Loss Functions**

**Common choices for ECT regression**:

1. **MSE Loss** (simple, standard):
   ```python
   loss = nn.MSELoss()(predicted_ect, target_ect)
   ```

2. **Weighted MSE** (weight by importance):
   ```python
   loss = (weights * (predicted_ect - target_ect)**2).mean()
   ```

3. **Smooth L1 Loss** (robust to outliers):
   ```python
   loss = nn.SmoothL1Loss()(predicted_ect, target_ect)
   ```

4. **Custom ECT Loss** (domain-specific):
   - Penalize shape differences more
   - Weight by ECT curve significance

**You need to decide**: What loss function best captures ECT similarity?

---

### 6. **Logging and Monitoring**

**Standard options**:

1. **TensorBoard** (lightweight, built into PyTorch):
   ```python
   from torch.utils.tensorboard import SummaryWriter
   writer = SummaryWriter('logs/experiment_name')
   writer.add_scalar('Loss/train', loss, epoch)
   ```

2. **Weights & Biases** (wandb) - Popular in research:
   ```python
   import wandb
   wandb.init(project="compositional-ect")
   wandb.log({"loss": loss, "epoch": epoch})
   ```

3. **MLflow** (more enterprise-focused)

**What to log**:
- Training/validation loss
- Learning rate
- Model gradients (for debugging)
- Sample predictions (visualizations)
- Hyperparameters

---

### 7. **Evaluation Script** (`evaluate.py`)

**Standard evaluation metrics**:

1. **Quantitative metrics**:
   - MSE / RMSE
   - MAE (Mean Absolute Error)
   - Correlation coefficient
   - Custom ECT similarity metrics

2. **Qualitative analysis**:
   - Visual comparison of predicted vs. ground truth ECTs
   - Per-category performance
   - Failure case analysis

**Separate evaluation script allows**:
- Testing on held-out test set
- Model comparison
- Hyperparameter analysis

---

## Step-by-Step Implementation Plan

### Phase 1: Model Definition
1. Decide on model architecture
2. Create `model.py`
3. Test forward pass with dummy data
4. Verify output shapes match expectations

### Phase 2: Basic Training Loop
1. Create simple `train.py` with minimal training loop
2. Use a small subset of data (e.g., 100 samples)
3. Verify training runs without errors
4. Check loss decreases (overfitting check)

### Phase 3: Full Training Pipeline
1. Add validation loop
2. Implement checkpoint saving/loading
3. Add logging (TensorBoard or wandb)
4. Add learning rate scheduling
5. Add early stopping (optional)

### Phase 4: Evaluation and Analysis
1. Create `evaluate.py`
2. Compute metrics on test set
3. Visualize predictions
4. Analyze failure cases

### Phase 5: Experiment Management
1. Create multiple config files for experiments
2. Run ablation studies
3. Hyperparameter tuning
4. Model comparison

---

## Standard Best Practices

### Reproducibility
- Set random seeds everywhere (Python, NumPy, PyTorch)
- Save full config with each experiment
- Version control code (Git)
- Document environment (requirements.txt or environment.yml)

### Debugging
- Start with tiny dataset (10-100 samples)
- Overfit on single batch first
- Use gradient clipping if training unstable
- Check for NaN/Inf values
- Visualize inputs and outputs frequently

### Efficiency
- Use mixed precision training (fp16) for speed
- Profile code to find bottlenecks
- Use DataLoader workers for I/O parallelism
- Cache expensive computations (you have ECT caching ✓)
- Use GPU if available

### Organization
- One experiment = one config file + one checkpoint directory
- Clear naming conventions (exp_001_baseline, exp_002_larger_model, etc.)
- Keep detailed experiment log/notes
- Archive successful experiments

---

## Integration with Your Existing Code

### What you have (✓):
- `CompositionalECTDataset` - Ready to use with DataLoader
- `collate_compositional_batch` - Custom collate function
- Tested data pipeline from loading → segmentation → ECT
- Configuration system (config.yaml)

### What you need to add:
1. **model.py**: Model architecture
2. **train.py**: Training loop using your dataset
3. **evaluate.py**: Evaluation metrics and visualization

### Minimal changes needed:
- Your existing code is well-structured!
- Main addition: wrap `CompositionalECTDataset` in `DataLoader`
- Your dataset already returns proper format for training

---

## Recommended Next Steps

### Immediate (to start training):
1. **Define model architecture** (model.py)
   - Input: `part_ects`, `part_features`, `masks`
   - Output: `predicted_whole_ect`
   - Consider: Transformer, DeepSets, PointNet-style aggregation

2. **Create minimal train.py**:
   - Load dataset with DataLoader
   - Initialize model
   - Simple training loop (forward, loss, backward)
   - Print loss every N iterations

3. **Sanity check**:
   - Overfit on 10 samples
   - Verify loss goes to ~0

### Short-term (for proper training):
4. Add validation loop
5. Add checkpoint saving
6. Add TensorBoard logging
7. Train on full dataset

### Medium-term (for research):
8. Create evaluation script
9. Add multiple experiments
10. Hyperparameter tuning
11. Ablation studies

---

## Example Workflow

```bash
# 1. Test individual components (you've done this ✓)
python src/shapenet.py
python src/segment.py
python src/ect.py

# 2. Test full dataset
python src/dataset.py  # Add __main__ block to test

# 3. Test model (create first)
python src/model.py

# 4. Start training
python src/train.py --config configs/experiment_001.yaml

# 5. Monitor training
tensorboard --logdir logs/

# 6. Evaluate
python src/evaluate.py --checkpoint checkpoints/best_model.pt

# 7. Run experiments
python src/train.py --config configs/experiment_002.yaml
```

---

## Additional Resources

### PyTorch Training Tutorials:
- PyTorch official tutorial: Training a Classifier
- PyTorch Lightning (high-level training framework)
- Fast.ai (opinionated ML framework)

### Project Templates:
- pytorch-template (GitHub)
- cookiecutter-data-science
- Lightning-Hydra-Template (research-oriented)

### Papers with Code:
- Often includes training scripts for reproducibility
- Good examples of standard practices

---

## Questions to Answer Before Coding

1. **Model Architecture**: What type of model? (Transformer, GNN, etc.)
2. **Loss Function**: MSE, custom, or other?
3. **Batch Size**: 16, 32, 64? (depends on GPU memory)
4. **Learning Rate**: Start with 1e-3 or 1e-4?
5. **Optimizer**: Adam, AdamW, SGD?
6. **Epochs**: How many? (50-200 typical for small datasets)
7. **Validation Split**: 80/20 or 90/10?
8. **Logging**: TensorBoard or wandb?
9. **Checkpointing**: Save every N epochs or best only?
10. **Early Stopping**: Yes or no? Patience?

---

## Summary

Your current code is well-structured and ready for training integration. The main missing pieces are:

1. **Model definition** (model.py)
2. **Training script** (train.py)
3. **Evaluation script** (evaluate.py)

Follow standard ML practices:
- Separate data/model/training logic
- Use configuration files
- Log everything
- Start simple, add complexity gradually
- Test on small data first

You're in a great position to start training! 🚀
