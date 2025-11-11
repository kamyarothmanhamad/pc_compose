
import sys
import torch
import matplotlib.pyplot as plt
import trimesh
import numpy as np

ect_base_path = "/home/kamyar/phd_research/project_codebases/dect"
sys.path.append(ect_base_path)

from dect.ect import compute_ect
from dect.directions import generate_uniform_directions
from dect.ect_fn import indicator

# from pc_segmentor import 
from pc_segmentor import load_and_segment_point_cloud
from utils import extract_segment_features, plot_point_cloud_and_segments

##############################################
######## loading dataset & preprocess ########
##############################################

# Load and segment a point cloud
pc, segments, seg_ids, labels = load_and_segment_point_cloud(
    dataset_name='shapenet',
    data_root='/home/kamyar/phd_research/project_codebases/ECT/Pointnet_Pointnet2_pytorch/data/shapenetcore_partanno_segmentation_benchmark_v0_normal',
    segmentation_strategy='semantic',
    sample_idx=0,
    normalize = True,
    num_clusters=4
)


# Check normalization
print("\n=== Point Cloud Normalization Check ===")
coords = pc[:, :3]  # Extract xyz coordinates

# 1. Check centering
centroid = coords.mean(axis=0)
print(f"Centroid: {centroid}")
print(f"  (Should be close to [0, 0, 0])")

# 2. Check scaling
distances = np.sqrt(np.sum(coords**2, axis=1))
max_dist = distances.max()
min_dist = distances.min()
mean_dist = distances.mean()

print(f"\nDistances from origin:")
print(f"  Max:  {max_dist:.6f} (should be ≈ 1.0)")
print(f"  Min:  {min_dist:.6f}")
print(f"  Mean: {mean_dist:.6f}")

# 3. Check coordinate ranges
print(f"\nCoordinate ranges:")
print(f"  X: [{coords[:, 0].min():.3f}, {coords[:, 0].max():.3f}]")
print(f"  Y: [{coords[:, 1].min():.3f}, {coords[:, 1].max():.3f}]")
print(f"  Z: [{coords[:, 2].min():.3f}, {coords[:, 2].max():.3f}]")
print("  (All should be in range [-1, 1])")

# 4. Quick visualization check
print(f"\nFirst 5 points:\n{coords[:5]}")
print("=" * 40 + "\n")


####################################
######## ECT computation ###########
####################################

directions = generate_uniform_directions(num_thetas=64, d=3, seed=42, device='cpu')

device = directions.device
dtype = directions.dtype

def to_dir_tensor(x):
    """Convert numpy or tensor to the same device/dtype as `directions`."""
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(x, device=device, dtype=dtype)


heights = (to_dir_tensor(pc[:, :3]) @ directions).flatten()
min_h, max_h = heights.min().item(), heights.max().item()
radius = max(abs(min_h), abs(max_h))

print(f"Global ECT radius: {radius:.4f}")

# segment_features = []
for i, segment in enumerate(segments):
    print(f"Segment {seg_ids[i]}: {len(segment)} points")

    # Convert once via helper
    segment_t = to_dir_tensor(segment[:, :3])


    # Check normalization
    print("\n=== Point Cloud Segments Normalization Check ===")
    coords = segment_t[:, :3]  # Extract xyz coordinates

    # 1. Check centering
    centroid = coords.mean(axis=0)
    print(f"Centroid: {centroid}")
    print(f"  (Should be close to [0, 0, 0])")

    # 2. Check scaling
    distances = torch.sqrt(torch.sum(coords**2, dim=1))
    max_dist = distances.max().item()
    min_dist = distances.min().item()
    mean_dist = distances.mean().item()

    print(f"\nDistances from origin:")
    print(f"  Max:  {max_dist:.6f} (should be ≈ 1.0)")
    print(f"  Min:  {min_dist:.6f}")
    print(f"  Mean: {mean_dist:.6f}")

    # 3. Check coordinate ranges
    print(f"\nCoordinate ranges:")
    print(f"  X: [{coords[:, 0].min():.3f}, {coords[:, 0].max():.3f}]")
    print(f"  Y: [{coords[:, 1].min():.3f}, {coords[:, 1].max():.3f}]")
    print(f"  Z: [{coords[:, 2].min():.3f}, {coords[:, 2].max():.3f}]")
    print("  (All should be in range [-1, 1])")

    # 4. Quick visualization check
    print(f"\nFirst 5 points:\n{coords[:5]}")
    print("=" * 40 + "\n")


    ect_segment = compute_ect(
        x=segment_t,
        v=directions,
        radius=radius,
        ect_fn=indicator,
        scale=1.0,
        resolution=64
    )
    print(f"ECT shape for segment {seg_ids[i]}: {tuple(ect_segment.shape)}")

    # Visualize as an image.
    plt.figure(figsize=(12, 12))  # Wider figure
    plt.imshow(ect_segment.detach().squeeze().numpy().T)
    plt.show()

    # pc_seg = trimesh.PointCloud(vertices=segment_t)
    # pc_seg.show()

    # # Extract additional features
    # features = extract_segment_features(segment, pc, seg_ids[i])
    # segment_features.append(features)
    
    # print(f"  Size fraction: {features['size_fraction']:.3f}")
    # print(f"  BBox dims: {features['bbox_dims']}")
    # print(f"  Part ID: {features['part_id']}")


plot_point_cloud_and_segments(pc, segments, seg_ids, segmentation_strategy='semantic')


ect_whole = compute_ect(
    x=to_dir_tensor(pc[:, :3]),
    v=directions,           
    radius=radius,
    ect_fn=indicator,
    scale=1.0,
    resolution=64
) 

print(f"ECT shape for whole point cloud: {tuple(ect_whole.shape)}")

# Visualize as an image.
plt.figure(figsize=(12, 12)) 
plt.imshow(ect_whole.detach().squeeze().numpy().T)
plt.show()


####################################
######## ???? ###########
####################################


