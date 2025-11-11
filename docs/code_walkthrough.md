# Code Walkthrough: Data Pipeline

This document provides a detailed walkthrough of the data pipeline implementation for quick onboarding.

## Quick Navigation

- [Pipeline Overview](#pipeline-overview)
- [Module Details](#module-details)
- [Usage Examples](#usage-examples)
- [Common Issues](#common-issues)

---

## Pipeline Overview

```mermaid
graph TD
    A[ShapeNet Dataset] -->|shapenet.py| B[Filtered Samples]
    B -->|segment.py| C[Point Cloud Segments]
    C -->|ect.py| D[Part ECTs]
    C -->|segment.py| E[Structural Features]
    D --> F[dataset.py: ECTCompositionDataset]
    E --> F
    F -->|collate_fn| G[Training Batches]
```

---

## Module Details

### 1. shapenet.py - Dataset Loading

**Purpose:** Load and filter ShapeNet point clouds.

**Key Functions:**

```python
dataset, valid_indices = load_base_dataset(
    data_root='/path/to/shapenet',
    split='train',
    npoints=2048,
    category_filter='Chair',    # Optional
    num_parts_filter=3          # Optional
)
```

**Filtering Logic:**
- Category filtering: Match class labels to category names
- Part filtering: Check `len(np.unique(seg))` against target count
- Handles random sampling inconsistencies (checks 3 times)

**Output:**
- `dataset`: PartNormalDataset instance
- `valid_indices`: List of indices passing filters (or None)

---

### 2. segment.py - Segmentation & Features

**Purpose:** Segment point clouds and extract features.

**Key Functions:**

```python
# Segmentation
segments, segment_ids = segment_point_cloud(
    pc=point_cloud,
    labels=seg_labels,  # For semantic segmentation
    strategy='semantic'  # or 'kmeans', 'spatial_grid'
)

# Feature extraction
part_features = extract_features_from_segments(
    segments=segments,
    segment_ids=segment_ids,
    whole_pc=point_cloud
)
```

**Feature Dictionary Structure:**
```python
{
    'size_fraction': 0.312,              # Scalar
    'normalized_bbox_dims': [0.45, 0.89, 0.71],  # 3D
    'aspect_ratios': [0.79, 0.62],       # 2D
    'relative_position': [0.12, -0.45, 0.08],  # 3D
    'volume_fraction': 0.256,            # Scalar
    'part_id': 0                         # Integer
}
```

---

### 3. ect.py - ECT Computation

**Purpose:** Compute ECT with consistent normalization.

**Key Functions:**

```python
# Step 1: Compute global radius
radius = compute_global_ect_radius(pc, directions)

# Step 2: Compute whole ECT (for normalization)
whole_ect = compute_ect(
    points=pc,
    directions=directions,
    radius=radius,
    resolution=64,
    normalize=True
)
global_max = whole_ect.max()

# Step 3: Compute part ECTs (using same radius & max)
part_ect = compute_ect(
    points=part_pc,
    directions=directions,
    radius=radius,
    global_max=global_max,
    normalize=True
)
```

**Normalization Strategy:**
1. Use **global radius** from whole object for all parts
2. Normalize all ECTs by **global maximum** from whole ECT
3. Ensures parts and whole share coordinate system

---

### 4. dataset.py - PyTorch Dataset

**Purpose:** Main dataset class for training.

**Key Class:**

```python
dataset = ECTCompositionDataset(
    split='train',
    cache_dir='./cache',
    use_cache=True,
    config_override={'ect': {'num_thetas': 64}}
)

# Access samples
sample = dataset[0]
# Returns:
# {
#     'part_ects': Tensor (num_parts, num_thetas, resolution),
#     'part_features': List[Dict],
#     'whole_ect': Tensor (num_thetas, resolution),
#     'num_parts': int,
#     'category': str,
#     'sample_idx': int
# }
```

**Caching:**
```python
# Precompute all ECTs (saves time during training)
dataset.precompute_cache(verbose=True)
```

**DataLoader:**
```python
from torch.utils.data import DataLoader
from dataset import collate_fn

dataloader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=4
)

# Batch structure:
batch = next(iter(dataloader))
# {
#     'part_ects': (batch, num_parts, num_thetas, resolution),
#     'part_features': List of length batch,
#     'whole_ect': (batch, num_thetas, resolution),
#     'num_parts': (batch,),
#     'categories': List[str],
#     'sample_indices': List[int]
# }
```

---

## Usage Examples

### Example 1: Load Filtered Dataset

```python
from dataset import ECTCompositionDataset

# Load chairs with 3 parts
dataset = ECTCompositionDataset(
    split='train',
    config_override={
        'dataset': {
            'category_filter': 'Chair',
            'num_parts_filter': 3
        }
    }
)

print(f"Dataset size: {len(dataset)}")
sample = dataset[0]
print(f"Part ECTs: {sample['part_ects'].shape}")
print(f"Whole ECT: {sample['whole_ect'].shape}")
```

### Example 2: Iterate Through Batches

```python
from dataset import create_dataloaders

dataloaders = create_dataloaders(
    batch_size=16,
    num_workers=4,
    splits=['train', 'test']
)

for batch in dataloaders['train']:
    part_ects = batch['part_ects']  # (16, 3, 64, 64)
    whole_ect = batch['whole_ect']  # (16, 64, 64)
    # ... training logic ...
    break
```

### Example 3: Export Filtered Dataset

```python
from export_filtered_dataset import export_filtered_jsons

export_filtered_jsons(
    output_dir='./filtered_datasets/Chair_3parts',
    data_root='/path/to/shapenet',
    category_filter='Chair',
    num_parts_filter=3,
    splits=['train', 'test', 'val']
)

# Creates:
# filtered_datasets/Chair_3parts/
#   ├── filtered_train_file_list.json
#   ├── filtered_test_file_list.json
#   ├── filtered_val_file_list.json
#   └── filter_metadata.json
```

---

## Common Issues

### Issue 1: Inconsistent Part Counts

**Problem:** Sample has different part count on each load.

**Cause:** ShapeNet's PartNormalDataset uses random sampling (`np.random.choice`).

**Solution:** 
- Implemented in `filter_dataset_by_num_parts()`: checks 3 times
- In `ECTCompositionDataset.__getitem__()`: retries up to 10 times

### Issue 2: ECT Normalization

**Problem:** Part ECTs have different scales than whole ECT.

**Cause:** Independent normalization per part.

**Solution:**
- Use `global_max` from whole ECT for all parts
- Ensures parts ≤ 1.0 and comparable to whole

### Issue 3: Variable Part Counts

**Problem:** Cannot batch samples with different `num_parts`.

**Cause:** `collate_fn` requires fixed dimensions.

**Solution (current):** Filter to fixed part count.

**Solution (future):** Implement padding/masking:
```python
# Pseudocode for variable parts
max_parts = max(batch_num_parts)
padded_part_ects = torch.zeros(batch, max_parts, num_thetas, resolution)
mask = torch.zeros(batch, max_parts, dtype=torch.bool)
for i, sample in enumerate(batch):
    n = sample['num_parts']
    padded_part_ects[i, :n] = sample['part_ects']
    mask[i, :n] = True
```

---

## Testing

Each module has standalone tests:

```bash
# Test dataset loading
python shapenet.py

# Test segmentation
python segment.py

# Test ECT computation
python ect.py

# Test full pipeline
python dataset.py

# Test export
python export_filtered_dataset.py --category Chair --num_parts 3
```

---

## Configuration

Edit `config.yaml`:

```yaml
dataset:
  category_filter: Chair
  num_parts_filter: 3
  npoints: 2048

ect:
  num_thetas: 64
  resolution: 64
  normalize: true
  cache_ect: true

segmentation:
  strategy: semantic  # or 'kmeans'
  num_clusters: 4
```

---

**Questions? See `project_update.md` or contact Kamyar.**
