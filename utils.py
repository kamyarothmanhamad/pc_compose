import numpy as np
import matplotlib.pyplot as plt

def extract_segment_features(segment, whole_pc, seg_id):
    """
    Extract additional features for a segment with normalized encodings.
    
    Parameters
    ----------
    segment : np.ndarray
        Segment points (N x 3 or N x 6)
    whole_pc : np.ndarray
        Whole point cloud for reference
    seg_id : int
        Semantic part label
    
    Returns
    -------
    dict
        Feature dictionary with normalized values
    """
    coords = segment[:, :3]
    whole_coords = whole_pc[:, :3]
    
    # 1. Size fraction (essential)
    size_fraction = len(segment) / len(whole_pc)
    
    # 2. Bounding box dimensions
    seg_bbox_min = coords.min(axis=0)
    seg_bbox_max = coords.max(axis=0)
    seg_bbox_dims = seg_bbox_max - seg_bbox_min
    
    # 3. Normalize bbox by whole object's bbox
    whole_bbox_min = whole_coords.min(axis=0)
    whole_bbox_max = whole_coords.max(axis=0)
    whole_bbox_dims = whole_bbox_max - whole_bbox_min
    
    # Normalized bbox dimensions (values in [0, 1])
    normalized_bbox_dims = seg_bbox_dims / (whole_bbox_dims + 1e-8)
    
    # 4. Aspect ratios (shape descriptor, rotation-invariant)
    # Sort dimensions in descending order
    sorted_dims = np.sort(seg_bbox_dims)[::-1]  # [largest, medium, smallest]
    
    # Compute aspect ratios
    aspect_ratios = np.array([
        sorted_dims[1] / (sorted_dims[0] + 1e-8),  # medium/largest (flatness)
        sorted_dims[2] / (sorted_dims[0] + 1e-8)   # smallest/largest (needle-ness)
    ])
    # Values in [0, 1]: closer to 0 = more elongated/flat, closer to 1 = more isotropic
    
    # 5. Relative position (spatial relationship)
    seg_centroid = coords.mean(axis=0)
    whole_centroid = whole_coords.mean(axis=0)
    
    # Normalize by half of whole bbox (typically gives values in [-1, 1])
    relative_position = (seg_centroid - whole_centroid) / (whole_bbox_dims / 2 + 1e-8)
    
    # 6. Part ID (to be one-hot encoded later)
    part_id = seg_id
    
    # 7. Optional: bbox volume fraction
    seg_bbox_volume = np.prod(seg_bbox_dims)
    whole_bbox_volume = np.prod(whole_bbox_dims)
    volume_fraction = seg_bbox_volume / (whole_bbox_volume + 1e-8)
    
    return {
        'size_fraction': size_fraction,              # Scalar [0, 1]
        'normalized_bbox_dims': normalized_bbox_dims, # [3], values in [0, 1]
        'aspect_ratios': aspect_ratios,              # [2], values in [0, 1]
        'relative_position': relative_position,      # [3], typically in [-1, 1]
        'volume_fraction': volume_fraction,          # Scalar [0, 1]
        'part_id': part_id,                          # Integer
        # 'num_points': len(segment)                   # Integer
    }







def plot_point_cloud_and_segments(point_cloud, segments, segment_ids, segmentation_strategy='custom', save_path=None):
    """
    Visualize original and segmented point cloud.

    Parameters
    ----------
    point_cloud : np.ndarray
        The original point cloud (N x 3 or N x 6)
    segments : List[np.ndarray]
        List of segmented point clouds
    segment_ids : List[int]
        List of segment identifiers
    segmentation_strategy : str
        Name of the segmentation strategy (for plot title)
    save_path : str or None
        Path to save the visualization. If None, display interactively.
    """
    fig = plt.figure(figsize=(15, 5))

    # Plot 1: Original point cloud
    ax1 = fig.add_subplot(131, projection='3d')
    points_xyz = point_cloud[:, :3]
    ax1.scatter(points_xyz[:, 0], points_xyz[:, 1], points_xyz[:, 2], 
                c='blue', s=1, alpha=0.6)
    ax1.set_title('Original Point Cloud')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')

    # Plot 2: Segmented point cloud (colored by segment)
    ax2 = fig.add_subplot(132, projection='3d')
    colors = plt.cm.tab20(np.linspace(0, 1, len(segments)))
    for i, seg in enumerate(segments):
        seg_xyz = seg[:, :3]
        ax2.scatter(seg_xyz[:, 0], seg_xyz[:, 1], seg_xyz[:, 2],
                   c=[colors[i]], s=1, alpha=0.8, label=f'Seg {segment_ids[i]}')
    ax2.set_title(f'Segmented ({segmentation_strategy})')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    if len(segments) <= 10:
        ax2.legend(markerscale=5, fontsize=8)

    # Plot 3: Segment distribution
    ax3 = fig.add_subplot(133)
    segment_sizes = [len(seg) for seg in segments]
    ax3.bar(range(len(segments)), segment_sizes, color=colors)
    ax3.set_xlabel('Segment ID')
    ax3.set_ylabel('Number of Points')
    ax3.set_title('Segment Size Distribution')
    ax3.set_xticks(range(len(segments)))
    ax3.set_xticklabels([str(sid) for sid in segment_ids], rotation=45)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nVisualization saved to: {save_path}")
    else:
        plt.show()

    plt.close()