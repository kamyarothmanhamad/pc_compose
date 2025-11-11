"""
Experiment: Point Cloud Segmentation Visualization

This script visualizes different point cloud segmentation strategies.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
from sklearn.cluster import KMeans
from mpl_toolkits.mplot3d import Axes3D

# Add parent directories to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.append(os.path.join(os.path.dirname(__file__), '../Pointnet_Pointnet2_pytorch'))

from data_utils.S3DISDataLoader import S3DISDataset
from data_utils.ShapeNetDataLoader import PartNormalDataset


class PointCloudSegmenter:
    """Handles various point cloud segmentation strategies."""
    
    def __init__(self, strategy='spatial_grid', **kwargs):
        """
        Parameters
        ----------
        strategy : str
            'spatial_grid', 'kmeans', 'random', or 'semantic'
        kwargs : dict
            Strategy-specific parameters
        """
        self.strategy = strategy
        self.kwargs = kwargs
    
    def segment_spatial_grid(self, points: np.ndarray, grid_size: float = 0.5) -> Tuple[List[np.ndarray], List[int]]:
        """Segment using spatial grid."""
        segments = []
        segment_ids = []
        
        min_coords = points[:, :3].min(axis=0)
        max_coords = points[:, :3].max(axis=0)
        
        grid_dims = np.ceil((max_coords - min_coords) / grid_size).astype(int)
        
        segment_id = 0
        for i in range(grid_dims[0]):
            for j in range(grid_dims[1]):
                for k in range(grid_dims[2]):
                    cell_min = min_coords + np.array([i, j, k]) * grid_size
                    cell_max = cell_min + grid_size
                    
                    mask = np.all((points[:, :3] >= cell_min) & (points[:, :3] < cell_max), axis=1)
                    if mask.sum() > 10:  # Minimum points threshold
                        segments.append(points[mask])
                        segment_ids.append(segment_id)
                        segment_id += 1
        
        return segments, segment_ids
    
    def segment_kmeans(self, points: np.ndarray, num_clusters: int = 4) -> Tuple[List[np.ndarray], List[int]]:
        """Segment using K-means clustering on xyz coordinates."""
        kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(points[:, :3])
        
        segments = []
        segment_ids = []
        for i in range(num_clusters):
            mask = labels == i
            if mask.sum() > 0:
                segments.append(points[mask])
                segment_ids.append(i)
        
        return segments, segment_ids
    
    def segment_random(self, points: np.ndarray, num_segments: int = 4) -> Tuple[List[np.ndarray], List[int]]:
        """Randomly partition points."""
        indices = np.random.permutation(len(points))
        segment_size = len(points) // num_segments
        
        segments = []
        segment_ids = []
        for i in range(num_segments):
            start_idx = i * segment_size
            end_idx = start_idx + segment_size if i < num_segments - 1 else len(points)
            segments.append(points[indices[start_idx:end_idx]])
            segment_ids.append(i)
        
        return segments, segment_ids
    
    def segment_semantic(self, points: np.ndarray, labels: np.ndarray) -> Tuple[List[np.ndarray], List[int]]:
        """Segment based on semantic labels (if available)."""
        unique_labels = np.unique(labels)
        segments = []
        segment_ids = []
        
        for label in unique_labels:
            mask = labels == label
            if mask.sum() > 0:
                segments.append(points[mask])
                segment_ids.append(int(label))
        
        return segments, segment_ids
    
    def segment(self, points: np.ndarray, labels: Optional[np.ndarray] = None) -> Tuple[List[np.ndarray], List[int]]:
        """Apply the selected segmentation strategy."""
        if self.strategy == 'spatial_grid':
            grid_size = self.kwargs.get('grid_size', 0.5)
            return self.segment_spatial_grid(points, grid_size)
        elif self.strategy == 'kmeans':
            num_clusters = self.kwargs.get('num_clusters', 4)
            return self.segment_kmeans(points, num_clusters)
        elif self.strategy == 'random':
            num_segments = self.kwargs.get('num_segments', 4)
            return self.segment_random(points, num_segments)
        elif self.strategy == 'semantic' and labels is not None:
            return self.segment_semantic(points, labels)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")


def find_data_root(dataset_name: str) -> Optional[str]:
    """
    Try to find the dataset in common locations.
    
    Parameters
    ----------
    dataset_name : str
        's3dis' or 'shapenet'
    
    Returns
    -------
    str or None
        Path to dataset if found
    """
    if dataset_name == 's3dis':
        possible_paths = [
            'data/stanford_indoor3d/',
            '../data/stanford_indoor3d/',
            '../../data/stanford_indoor3d/',
            '/data/yxu/PointNonLocal/data/stanford_indoor3d/',
            os.path.expanduser('~/data/stanford_indoor3d/')
        ]
    elif dataset_name == 'shapenet':
        possible_paths = [
            'data/shapenetcore_partanno_segmentation_benchmark_v0_normal',
            '../data/shapenetcore_partanno_segmentation_benchmark_v0_normal',
            '../../data/shapenetcore_partanno_segmentation_benchmark_v0_normal',
            '../../Pointnet_Pointnet2_pytorch/data/shapenetcore_partanno_segmentation_benchmark_v0_normal',
            os.path.expanduser('~/data/shapenetcore_partanno_segmentation_benchmark_v0_normal')
        ]
    else:
        return None
    
    for path in possible_paths:
        if os.path.exists(path):
            print(f"Found dataset at: {path}")
            return path
    
    return None


def load_and_segment_point_cloud(
    dataset_name: str = 's3dis',
    data_root: Optional[str] = None,
    segmentation_strategy: str = 'kmeans',
    sample_idx: int = 0,
    # normalize: bool = True,
    **segmentation_kwargs
) -> Tuple[np.ndarray, List[np.ndarray], List[int], Optional[np.ndarray]]:
    """
    Load a dataset and segment a single point cloud.
    This function can be imported and used in other scripts.
    
    Parameters
    ----------
    dataset_name : str
        's3dis' or 'shapenet'
    data_root : str or None
        Path to dataset. If None, will try to auto-detect.
    segmentation_strategy : str
        'spatial_grid', 'kmeans', 'random', or 'semantic'
    sample_idx : int
        Index of the sample to load and segment
    normalize : bool, default=True
        If True, center and normalize the point cloud to unit sphere
    **segmentation_kwargs
        Additional arguments for segmentation (e.g., num_clusters=5, grid_size=0.3)
    
    Returns
    -------
    point_cloud : np.ndarray
        The original point cloud (N x 3 or N x 6), normalized if normalize=True
    segments : List[np.ndarray]
        List of segmented point clouds
    segment_ids : List[int]
        List of segment identifiers
    labels : np.ndarray or None
        Ground truth labels if available
    
    Examples
    --------
    >>> # Example 1: K-means segmentation with normalization
    >>> pc, segments, seg_ids, labels = load_and_segment_point_cloud(
    ...     dataset_name='shapenet',
    ...     segmentation_strategy='kmeans',
    ...     sample_idx=0,
    ...     num_clusters=4,
    ...     normalize=True
    ... )
    
    >>> # Example 2: Semantic segmentation without normalization
    >>> pc, segments, seg_ids, labels = load_and_segment_point_cloud(
    ...     dataset_name='shapenet',
    ...     segmentation_strategy='semantic',
    ...     sample_idx=5,
    ...     normalize=False
    ... )
    
    >>> # Example 3: Spatial grid segmentation
    >>> pc, segments, seg_ids, labels = load_and_segment_point_cloud(
    ...     dataset_name='s3dis',
    ...     data_root='/path/to/dataset',
    ...     segmentation_strategy='spatial_grid',
    ...     sample_idx=10,
    ...     grid_size=0.5
    ... )
    """
    # Auto-detect data root if not provided
    if data_root is None:
        data_root = find_data_root(dataset_name)
        if data_root is None:
            raise ValueError(f"Could not find dataset '{dataset_name}'. Please provide data_root.")
    
    if not os.path.exists(data_root):
        raise ValueError(f"Dataset path does not exist: {data_root}")
    
    # Load dataset
    if dataset_name == 's3dis':
        dataset = S3DISDataset(
            split='test',
            data_root=data_root,
            num_point=4096,
            test_area=5,
            block_size=1.0,
            sample_rate=1.0,
            transform=None
        )
    elif dataset_name == 'shapenet':
        dataset = PartNormalDataset(
            root=data_root,
            npoints=2048,
            split='train',
            normal_channel=False
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Use 's3dis' or 'shapenet'.")
    
    # Validate sample index
    if sample_idx >= len(dataset):
        raise ValueError(f"sample_idx {sample_idx} out of range (dataset size: {len(dataset)})")
    
    # Load specific sample
    if dataset_name == 's3dis':
        point_cloud, labels = dataset[sample_idx]
    else:  # shapenet
        point_cloud, cls, labels = dataset[sample_idx]
    
    # # Normalize point cloud if requested
    # if normalize:
    #     # Center the point cloud
    #     centroid = np.mean(point_cloud[:, :3], axis=0)
    #     point_cloud[:, :3] -= centroid
        
    #     # Scale to unit sphere
    #     max_dist = np.max(np.sqrt(np.sum(point_cloud[:, :3]**2, axis=1)))
    #     point_cloud[:, :3] /= max_dist
    
    # Initialize segmenter
    segmenter = PointCloudSegmenter(strategy=segmentation_strategy, **segmentation_kwargs)
    
    # Segment point cloud
    if segmentation_strategy == 'semantic':
        segments, segment_ids = segmenter.segment(point_cloud, labels)
    else:
        segments, segment_ids = segmenter.segment(point_cloud)
    
    return point_cloud, segments, segment_ids, labels


def visualize_point_cloud_segmentation(
    dataset_name: str = 's3dis',
    data_root: Optional[str] = None,
    segmentation_strategy: str = 'kmeans',
    sample_idx: int = 0,
    save_path: Optional[str] = None,
    **segmentation_kwargs
):
    """
    Load a dataset, segment a single point cloud, and visualize the segments.
    
    Parameters
    ----------
    dataset_name : str
        's3dis' or 'shapenet'
    data_root : str or None
        Path to dataset. If None, will try to auto-detect.
    segmentation_strategy : str
        'spatial_grid', 'kmeans', 'random', or 'semantic'
    sample_idx : int
        Index of the sample to visualize
    save_path : str or None
        Path to save the visualization. If None, display interactively.
    **segmentation_kwargs
        Additional arguments for segmentation (e.g., num_clusters=5, grid_size=0.3)
    """
    print("=" * 70)
    print("Point Cloud Segmentation Visualization")
    print("=" * 70)
    print(f"Dataset: {dataset_name}")
    print(f"Segmentation: {segmentation_strategy}")
    print(f"Sample: {sample_idx}")
    print("=" * 70)
    
    # Auto-detect data root if not provided
    if data_root is None:
        print("No data_root provided, attempting to auto-detect...")
        data_root = find_data_root(dataset_name)
        if data_root is None:
            print(f"\nERROR: Could not find dataset!")
            return
    
    if not os.path.exists(data_root):
        print(f"\nERROR: Dataset path does not exist: {data_root}")
        return
    
    # Load dataset
    print(f"\nLoading dataset from: {data_root}")
    if dataset_name == 's3dis':
        try:
            dataset = S3DISDataset(
                split='test',
                data_root=data_root,
                num_point=4096,
                test_area=5,
                block_size=1.0,
                sample_rate=1.0,
                transform=None
            )
        except Exception as e:
            print(f"Error loading S3DIS: {e}")
            return
    elif dataset_name == 'shapenet':
        try:
            dataset = PartNormalDataset(
                root=data_root,
                npoints=2048,
                split='train',
                normal_channel=False
            )
        except Exception as e:
            print(f"Error loading ShapeNet: {e}")
            return
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    print(f"Dataset loaded: {len(dataset)} samples")
    
    # Load specific sample
    if sample_idx >= len(dataset):
        print(f"ERROR: sample_idx {sample_idx} out of range (dataset size: {len(dataset)})")
        return
    
    if dataset_name == 's3dis':
        point_cloud, labels = dataset[sample_idx]
    else:  # shapenet
        point_cloud, cls, labels = dataset[sample_idx]
    
    print(f"\nPoint cloud shape: {point_cloud.shape}")
    
    # Initialize segmenter
    segmenter = PointCloudSegmenter(strategy=segmentation_strategy, **segmentation_kwargs)
    
    # Segment point cloud
    if segmentation_strategy == 'semantic':
        segments, segment_ids = segmenter.segment(point_cloud, labels)
    else:
        segments, segment_ids = segmenter.segment(point_cloud)
    
    print(f"\nSegmentation complete:")
    print(f"  Number of segments: {len(segments)}")
    for i, seg in enumerate(segments):
        print(f"  Segment {segment_ids[i]}: {len(seg)} points")
    
    # Create visualization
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
    
    return segments, segment_ids


def run_segmentation_experiment():
    """
    Example function to demonstrate various segmentation visualizations.
    """
    output_dir = 'outputs/segmentation_visualizations'
    os.makedirs(output_dir, exist_ok=True)
    
    # Example 1: ShapeNet with semantic segmentation
    print("\n" + "="*70)
    print("Example 1: ShapeNet with Semantic Segmentation")
    print("="*70)
    visualize_point_cloud_segmentation(
        dataset_name='shapenet',
        data_root='/home/kamyar/phd_research/project_codebases/ECT/Pointnet_Pointnet2_pytorch/data/shapenetcore_partanno_segmentation_benchmark_v0_normal',
        segmentation_strategy='semantic',
        sample_idx=0,
        save_path=os.path.join(output_dir, 'shapenet_semantic.png')
    )
    
    # Example 2: ShapeNet with K-means (4 clusters)
    print("\n" + "="*70)
    print("Example 2: ShapeNet with K-means (4 clusters)")
    print("="*70)
    visualize_point_cloud_segmentation(
        dataset_name='shapenet',
        data_root='/home/kamyar/phd_research/project_codebases/ECT/Pointnet_Pointnet2_pytorch/data/shapenetcore_partanno_segmentation_benchmark_v0_normal',
        segmentation_strategy='kmeans',
        sample_idx=0,
        num_clusters=4,
        save_path=os.path.join(output_dir, 'shapenet_kmeans_4.png')
    )
    
    # Example 3: ShapeNet with K-means (8 clusters)
    print("\n" + "="*70)
    print("Example 3: ShapeNet with K-means (8 clusters)")
    print("="*70)
    visualize_point_cloud_segmentation(
        dataset_name='shapenet',
        data_root='/home/kamyar/phd_research/project_codebases/ECT/Pointnet_Pointnet2_pytorch/data/shapenetcore_partanno_segmentation_benchmark_v0_normal',
        segmentation_strategy='kmeans',
        sample_idx=0,
        num_clusters=8,
        save_path=os.path.join(output_dir, 'shapenet_kmeans_8.png')
    )
    
    # Example 4: ShapeNet with spatial grid
    print("\n" + "="*70)
    print("Example 4: ShapeNet with Spatial Grid")
    print("="*70)
    visualize_point_cloud_segmentation(
        dataset_name='shapenet',
        data_root='/home/kamyar/phd_research/project_codebases/ECT/Pointnet_Pointnet2_pytorch/data/shapenetcore_partanno_segmentation_benchmark_v0_normal',
        segmentation_strategy='spatial_grid',
        sample_idx=0,
        grid_size=0.3,
        save_path=os.path.join(output_dir, 'shapenet_spatial_grid.png')
    )
    
    # Example 5: ShapeNet with random segmentation
    print("\n" + "="*70)
    print("Example 5: ShapeNet with Random Segmentation")
    print("="*70)
    visualize_point_cloud_segmentation(
        dataset_name='shapenet',
        data_root='/home/kamyar/phd_research/project_codebases/ECT/Pointnet_Pointnet2_pytorch/data/shapenetcore_partanno_segmentation_benchmark_v0_normal',
        segmentation_strategy='random',
        sample_idx=0,
        num_segments=6,
        save_path=os.path.join(output_dir, 'shapenet_random.png')
    )
    
    print("\n" + "="*70)
    print(f"All visualizations saved to: {output_dir}")
    print("="*70)




if __name__ == '__main__':
    run_segmentation_experiment()
