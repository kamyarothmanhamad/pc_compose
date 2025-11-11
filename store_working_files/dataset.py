"""
Standard data processing pipeline for compositional ECT learning.

Pipeline stages:
1. Load point cloud from dataset
2. Normalize to unit sphere (optional but recommended)
3. Segment into parts (semantic, kmeans, etc.)
4. Compute ECT for each segment
5. Extract structural features for each segment
6. Compute ground-truth whole-object ECT
7. Package into training sample
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import yaml
import numpy as np
import torch

# Load configuration
config_path = Path(__file__).parent / 'config.yaml'
with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

# Add external libraries to path
_ect_base_path = Path(config["ect_base_path"])
_pointnet_dataloader_path = Path(config["pointnet_dataloader_base_path"])
_parent_dir = Path(__file__).parent.parent

for path in [_ect_base_path, _pointnet_dataloader_path, _parent_dir]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

# ECT library imports
from dect.ect import compute_ect
from dect.directions import generate_uniform_directions
from dect.ect_fn import indicator

# Local imports
from pc_segmentor import PointCloudSegmenter
from utils import extract_segment_features

# Dataset loaders
from data_utils.ShapeNetDataLoader import PartNormalDataset

try:
    from data_utils.S3DISDataLoader import S3DISDataset
except ImportError:
    S3DISDataset = None


class CompositionalECTDataset:
    """
    Dataset that produces compositional ECT samples.
    
    Each sample contains:
    - part_ects: List of ECT tensors for each segment
    - part_features: List of structural feature dicts
    - whole_ect: Ground truth ECT for entire object
    - metadata: Additional info (num_parts, class_label, etc.)
    """
    
    def __init__(
        self,
        dataset_name: str = None,
        data_root: str = None,
        split: str = None,
        segmentation_strategy: str = None,
        num_thetas: int = None,
        ect_resolution: int = None,
        normalize: bool = None,
        cache_ect: bool = None,
        npoints: int = None,
        normal_channel: bool = None,
        **segmentation_kwargs
    ):
        """
        Parameters
        ----------
        dataset_name : str
            'shapenet' or 's3dis'
        data_root : str
            Path to dataset
        split : str
            'train', 'test', or 'val'
        segmentation_strategy : str
            'semantic', 'kmeans', 'spatial_grid', 'random'
        num_thetas : int
            Number of ECT directions
        ect_resolution : int
            Resolution for ECT computation
        normalize : bool
            Normalize point clouds to unit sphere
        cache_ect : bool
            Cache computed ECTs (recommended for speed)
        npoints : int
            Number of points to sample from each point cloud
        normal_channel : bool
            Whether to use normal channels (for ShapeNet)
        **segmentation_kwargs
            Arguments for segmentation (e.g., num_clusters=4)
        """
        self.dataset_name = dataset_name or config['dataset']['name']
        self.data_root = data_root or config['dataset']['data_root']
        self.split = split or config['dataset']['split']
        self.npoints = npoints or config['dataset']['npoints']
        self.normal_channel = normal_channel if normal_channel is not None else config['dataset'].get('normal_channel', False)

        self.segmentation_strategy = segmentation_strategy or config['segmentation']['strategy']
        self.normalize = normalize if normalize is not None else config['ect']['normalize']
        self.cache_ect = cache_ect if cache_ect is not None else config['ect']['cache_ect']
        
        self.segmentation_kwargs = {}
        self.segmentation_kwargs = {**config['segmentation']}
        self.segmentation_kwargs.pop('strategy', None)
        self.segmentation_kwargs.update(segmentation_kwargs)



        # ECT computation settings
        self.num_thetas = num_thetas or config['ect']['num_thetas']
        self.ect_resolution = ect_resolution or config['ect']['resolution']
        
        device = config.get('device', 'cpu')
        # Generate ECT directions once
        self.directions = generate_uniform_directions(
            num_thetas=self.num_thetas,
            d=3,
            seed=42,
            device=device
        )

        # Fix: Ensure directions has shape (num_thetas, 3)
        if self.directions.shape[0] == 3:
            self.directions = self.directions.T

        self.device = self.directions.device
        self.dtype = self.directions.dtype
        
        # Load underlying dataset
        self.base_dataset = self._load_base_dataset()
        
        # ECT cache
        self.ect_cache = {} if cache_ect else None
        
        # Initialize segmenter
        self.segmenter = PointCloudSegmenter(
            strategy=self.segmentation_strategy,
            **self.segmentation_kwargs
        )
        
        print(f"CompositionalECTDataset initialized:")
        print(f"  Dataset: {dataset_name}")
        print(f"  Split: {split}")
        print(f"  Samples: {len(self)}")
        print(f"  Segmentation: {segmentation_strategy}")
        print(f"  ECT directions: {num_thetas}")
        print(f"  ECT resolution: {ect_resolution}")
        print(f"  Normalize: {normalize}")
        print(f"  Cache ECT: {cache_ect}")
        
    def _load_base_dataset(self):
        """Load the base point cloud dataset."""
        if self.data_root is None:
            raise ValueError(f"data_root must be provided for {self.dataset_name}")
        
        if not os.path.exists(self.data_root):
            raise ValueError(f"Data root does not exist: {self.data_root}")
        
        if self.dataset_name == 'shapenet':
            dataset = PartNormalDataset(
                root=self.data_root,
                npoints=self.npoints,
                split=self.split,
                normal_channel=self.normal_channel
            )
            print(f"Loaded ShapeNet dataset from: {self.data_root}")
            return dataset
            
        elif self.dataset_name == 's3dis':
            if S3DISDataset is None:
                raise ImportError("S3DISDataset not available")
            
            # Determine test_area based on split
            test_area = 5 if self.split == 'test' else 6
            
            dataset = S3DISDataset(
                split=self.split,
                data_root=self.data_root,
                num_point=self.npoints,
                test_area=test_area,
                block_size=1.0,
                sample_rate=1.0,
                transform=None
            )
            print(f"Loaded S3DIS dataset from: {self.data_root}")
            return dataset
            
        else:
            raise ValueError(f"Unknown dataset: {self.dataset_name}")
    
    def _normalize_point_cloud(self, pc: np.ndarray) -> np.ndarray:
        """Normalize point cloud to unit sphere."""
        coords = pc[:, :3]
        centroid = coords.mean(axis=0)
        coords_centered = coords - centroid
        max_dist = np.max(np.sqrt(np.sum(coords_centered**2, axis=1)))
        coords_normalized = coords_centered / (max_dist + 1e-8)
        
        pc_normalized = pc.copy()
        pc_normalized[:, :3] = coords_normalized
        return pc_normalized
    
    def _compute_global_ect_radius(self, pc: np.ndarray) -> float:
        """Compute global ECT radius for consistency across segments."""
        pc_tensor = torch.as_tensor(pc[:, :3], device=self.device, dtype=self.dtype)
        # directions should already be (num_thetas, 3) after __init__ fix
        heights = (pc_tensor @ self.directions.T).flatten()
        min_h, max_h = heights.min().item(), heights.max().item()
        return max(abs(min_h), abs(max_h))
    
    def _compute_ect(self, points: np.ndarray, radius: float, normalize: bool = True) -> torch.Tensor:
        """
        Compute ECT for a point cloud.
        
        Parameters
        ----------
        points : np.ndarray
            Point cloud to compute ECT for
        radius : float
            Global radius for ECT computation (from whole object)
        normalize : bool
            If True, normalize ECT to [0, 1] range
        
        Returns
        -------
        torch.Tensor
            ECT of shape (num_thetas, resolution), normalized to [0, 1] range
        """
        points_tensor = torch.as_tensor(
            points[:, :3],
            device=self.device,
            dtype=self.dtype
        )
        
        ect = compute_ect(
            x=points_tensor,
            v=self.directions,
            radius=radius,
            ect_fn=indicator,
            scale=1.0,
            resolution=self.ect_resolution
        )
        
        # Squeeze any singleton dimensions to get (num_thetas, resolution)
        ect = ect.squeeze()
        
        # Ensure we have 2D tensor (num_thetas, resolution)
        if ect.dim() == 1:
            # Edge case: if only 1 direction, reshape to (1, resolution)
            ect = ect.unsqueeze(0)
        
        # CRITICAL FIX: Proper normalization
        # The ECT is essentially counting points at each height level
        # We need to normalize by BOTH the resolution AND the number of points
        if normalize and len(points) > 0:
            # Divide by number of points to get density
            ect = ect / len(points)
            
            # Additionally normalize to [0, 1] by dividing by max value
            # This ensures stable training
            max_val = ect.max()
            if max_val > 1e-8:  # Avoid division by zero
                ect = ect / max_val
        
        return ect  # Shape: (num_thetas, resolution), values in [0, 1]
    
    def __len__(self):
        """Return number of samples."""
        return len(self.base_dataset)
    
    def __getitem__(self, idx: int) -> Dict:
        """Get a single compositional ECT sample."""
        # Check cache first
        if self.ect_cache is not None and idx in self.ect_cache:
            return self.ect_cache[idx]
        
        # Load point cloud and labels
        pc, labels, cls_label = self._load_sample(idx)
        
        # Only normalize for datasets that don't pre-normalize (like S3DIS)
        if self.normalize and self.dataset_name != 'shapenet':
            pc = self._normalize_point_cloud(pc)
        
        # Segment point cloud
        segments, segment_ids = self._segment_point_cloud(pc, labels)
        
        # Compute global ECT radius from whole object
        radius = self._compute_global_ect_radius(pc)
        
        # STEP 1: Compute whole-object ECT (raw)
        whole_ect_raw = self._compute_ect_raw(pc, radius)
        
        # STEP 2: Compute shared normalization scale
        whole_num_points = len(pc)
        whole_ect_density = whole_ect_raw / whole_num_points
        ect_scale = whole_ect_density.max().item()
        
        if ect_scale < 1e-8:
            ect_scale = 1.0
        
        # STEP 3: Normalize whole ECT
        whole_ect = whole_ect_density / ect_scale  # [0, 1]
        
        # STEP 4: Compute part ECTs using SAME normalization
        part_ects = []
        part_features = []
        
        for seg, seg_id in zip(segments, segment_ids):
            # Compute raw ECT
            ect_raw = self._compute_ect_raw(seg, radius)
            
            # Apply SAME normalization as whole (key step!)
            ect_density = ect_raw / whole_num_points  # Use whole's point count
            ect_normalized = ect_density / ect_scale  # Use whole's scale
            
            part_ects.append(ect_normalized)
            
            features = extract_segment_features(seg, pc, seg_id)
            part_features.append(features)
        
        # Convert to tensors
        part_ects_tensor = torch.stack(part_ects)
        part_features_tensor = self._features_to_tensor(part_features)
        
        sample = {
            'part_ects': part_ects_tensor,
            'part_features': part_features_tensor,
            'whole_ect': whole_ect,
            'num_parts': len(segments),
            'sample_idx': idx,
            'class_label': cls_label,
            'ect_radius': radius,
            'ect_scale': ect_scale
        }
        
        # Cache if enabled
        if self.ect_cache is not None:
            self.ect_cache[idx] = sample
        
        return sample
    
    def _compute_ect_raw(self, points: np.ndarray, radius: float) -> torch.Tensor:
        """Compute raw ECT without normalization."""
        points_tensor = torch.as_tensor(
            points[:, :3],
            device=self.device,
            dtype=self.dtype
        )
        
        ect = compute_ect(
            x=points_tensor,
            v=self.directions,
            radius=radius,
            ect_fn=indicator,
            scale=1.0,
            resolution=self.ect_resolution
        )
        
        # Squeeze to 2D
        ect = ect.squeeze()
        if ect.dim() == 1:
            ect = ect.unsqueeze(0)
        
        return ect  # Raw counts
    
    def _features_to_tensor(self, features_list: List[Dict]) -> torch.Tensor:
        """
        Convert list of feature dicts to a single tensor.
        
        Feature vector per part:
        - size_fraction: 1
        - normalized_bbox_dims: 3
        - aspect_ratios: 2
        - relative_position: 3
        - volume_fraction: 1
        Total: 10 features (part_id handled separately or one-hot encoded)
        """
        feature_vectors = []
        
        for feat in features_list:
            vec = np.concatenate([
                [feat['size_fraction']],
                feat['normalized_bbox_dims'],
                feat['aspect_ratios'],
                feat['relative_position'],
                [feat['volume_fraction']]
            ])
            feature_vectors.append(vec)
        
        return torch.tensor(np.array(feature_vectors), dtype=torch.float32)
    
    def _load_sample(self, idx: int) -> Tuple[np.ndarray, np.ndarray, int]:
        """
        Load point cloud and labels from base dataset.
        
        Returns
        -------
        point_cloud : np.ndarray
            Point cloud (N x 3 or N x 6)
        labels : np.ndarray
            Part labels for each point
        class_label : int
            Class label (for ShapeNet)
        """
        if self.dataset_name == 'shapenet':
            point_cloud, cls, seg = self.base_dataset[idx]
            # cls is np.array([class_id]), extract the integer
            class_label = int(cls[0]) if isinstance(cls, np.ndarray) else int(cls)
            return point_cloud, seg, class_label
            
        elif self.dataset_name == 's3dis':
            point_cloud, labels = self.base_dataset[idx]
            # S3DIS doesn't have class labels per sample
            return point_cloud, labels, 0
            
        else:
            raise ValueError(f"Unknown dataset: {self.dataset_name}")
    
    def _segment_point_cloud(self, pc: np.ndarray, labels: np.ndarray) -> Tuple[List[np.ndarray], List[int]]:
        """Segment point cloud using specified strategy."""
        if self.segmentation_strategy == 'semantic':
            return self.segmenter.segment(pc, labels)
        else:
            return self.segmenter.segment(pc)


def collate_compositional_batch(batch: List[Dict]) -> Dict:
    """
    Custom collate function for variable number of parts per sample.
    
    Pads to max number of parts in batch and creates masks.
    
    Parameters
    ----------
    batch : List[Dict]
        List of samples from CompositionalECTDataset
    
    Returns
    -------
    dict with keys:
        'part_ects': (batch_size, max_parts, num_thetas, resolution)
        'part_features': (batch_size, max_parts, feature_dim)
        'masks': (batch_size, max_parts) - True for real parts, False for padding
        'whole_ects': (batch_size, num_thetas, resolution)
        'num_parts': (batch_size,)
        'class_labels': (batch_size,)
    """
    max_parts = max(sample['num_parts'] for sample in batch)
    batch_size = len(batch)
    
    # Get dimensions from first sample
    # part_ects has shape (num_parts, num_thetas, resolution)
    if batch[0]['part_ects'].dim() == 3:
        num_thetas = batch[0]['part_ects'].shape[1]
        resolution = batch[0]['part_ects'].shape[2]
    else:
        # Fallback: squeeze and check
        num_thetas = batch[0]['part_ects'].squeeze().shape[-2]
        resolution = batch[0]['part_ects'].squeeze().shape[-1]
    
    feature_dim = batch[0]['part_features'].shape[1]
    
    # Initialize padded tensors
    part_ects_padded = torch.zeros(batch_size, max_parts, num_thetas, resolution)
    part_features_padded = torch.zeros(batch_size, max_parts, feature_dim)
    masks = torch.zeros(batch_size, max_parts, dtype=torch.bool)
    
    # Stack whole_ects with proper dimensionality
    whole_ects_list = []
    for sample in batch:
        whole_ect = sample['whole_ect'].squeeze()
        # Ensure 2D: (num_thetas, resolution)
        if whole_ect.dim() == 1:
            whole_ect = whole_ect.unsqueeze(0)
        whole_ects_list.append(whole_ect)
    
    whole_ects = torch.stack(whole_ects_list)
    num_parts_list = torch.tensor([sample['num_parts'] for sample in batch])
    class_labels = torch.tensor([sample['class_label'] for sample in batch])
    
    # Fill in actual data
    for i, sample in enumerate(batch):
        n = sample['num_parts']
        # Ensure part_ects is 3D: (num_parts, num_thetas, resolution)
        part_ects = sample['part_ects'].squeeze()
        if part_ects.dim() == 2:
            # Single part, add parts dimension
            part_ects = part_ects.unsqueeze(0)
        
        part_ects_padded[i, :n] = part_ects
        part_features_padded[i, :n] = sample['part_features']
        masks[i, :n] = True
    
    return {
        'part_ects': part_ects_padded,
        'part_features': part_features_padded,
        'masks': masks,
        'whole_ects': whole_ects,
        'num_parts': num_parts_list,
        'class_labels': class_labels
    }
