"""
Unit tests for CompositionalECTDataset using actual data.

Run with:
    python test_dataset.py
    or
    pytest test_dataset.py -v
"""

import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from store_working_files.dataset import CompositionalECTDataset, collate_compositional_batch


class TestCompositionalECTDataset(unittest.TestCase):
    """Test suite for CompositionalECTDataset with real data."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures that are expensive to create."""
        # Load config
        config_path = Path(__file__).parent / 'src' / 'config.yaml'
        with open(config_path, 'r') as f:
            cls.config = yaml.safe_load(f)
        
        # Check if data exists
        data_root = cls.config['dataset']['data_root']
        if not os.path.exists(data_root):
            raise unittest.SkipTest(f"Dataset not found at {data_root}")
        
        print(f"\nUsing dataset at: {data_root}")
    
    def test_dataset_initialization_semantic(self):
        """Test dataset initialization with semantic segmentation."""
        
        num_thetas = self.config['ect']['num_thetas']
        ect_resolution = self.config['ect']['ect_resolution']

        dataset = CompositionalECTDataset(
            dataset_name=self.config['dataset']['name'],
            split=self.config['dataset']['split'],
            segmentation_strategy='semantic',
            num_thetas=num_thetas,
            ect_resolution=ect_resolution,
            cache_ect=False
        )
        
        self.assertGreater(len(dataset), 0)
        self.assertEqual(dataset.segmentation_strategy, 'semantic')
        self.assertEqual(dataset.num_thetas, num_thetas)
        self.assertEqual(dataset.ect_resolution, ect_resolution)
        print(f"✓ Dataset initialized: {len(dataset)} samples")
    
    def test_dataset_initialization_kmeans(self):
        """Test dataset initialization with k-means segmentation."""
        num_clusters = self.config['segmentation'].get('num_clusters', 4)
        
        dataset = CompositionalECTDataset(
            dataset_name=self.config['dataset']['name'],
            split=self.config['dataset']['split'],
            segmentation_strategy='kmeans',
            num_clusters=num_clusters,
            num_thetas=self.config['ect']['num_thetas'],
            ect_resolution=self.config['ect']['ect_resolution'],
            cache_ect=False
        )
        
        self.assertGreater(len(dataset), 0)
        self.assertEqual(dataset.segmentation_strategy, 'kmeans')
        self.assertIn('num_clusters', dataset.segmentation_kwargs)
        self.assertEqual(dataset.segmentation_kwargs['num_clusters'], num_clusters)
        print(f"✓ K-means dataset initialized: {len(dataset)} samples")
    
    def test_single_sample_semantic(self):
        """Test loading a single sample with semantic segmentation."""
        dataset = CompositionalECTDataset(
            dataset_name=self.config['dataset']['name'],
            split=self.config['dataset']['split'],
            segmentation_strategy='semantic',
            num_thetas=self.config['ect']['num_thetas'],
            ect_resolution=self.config['ect']['ect_resolution'],
            cache_ect=False
        )
        
        sample = dataset[0]
        
        # Check sample structure
        self.assertIn('part_ects', sample)
        self.assertIn('part_features', sample)
        self.assertIn('whole_ect', sample)
        self.assertIn('num_parts', sample)
        self.assertIn('class_label', sample)
        self.assertIn('ect_radius', sample)
        self.assertIn('ect_scale', sample)
        
        # Check types
        self.assertIsInstance(sample['part_ects'], torch.Tensor)
        self.assertIsInstance(sample['part_features'], torch.Tensor)
        self.assertIsInstance(sample['whole_ect'], torch.Tensor)
        self.assertIsInstance(sample['num_parts'], int)
        self.assertIsInstance(sample['class_label'], int)
        
        print(f"\n✓ Sample 0 structure validated")
        print(f"  Num parts: {sample['num_parts']}")
        print(f"  Class label: {sample['class_label']}")
        print(f"  Part ECTs shape: {sample['part_ects'].shape}")
        print(f"  Part features shape: {sample['part_features'].shape}")
        print(f"  Whole ECT shape: {sample['whole_ect'].shape}")
    
    def test_ect_shape_semantic(self):
        """Test ECT tensor shapes for semantic segmentation."""
        num_thetas = self.config['ect']['num_thetas']
        resolution = self.config['ect']['ect_resolution']
        
        dataset = CompositionalECTDataset(
            dataset_name=self.config['dataset']['name'],
            split=self.config['dataset']['split'],
            segmentation_strategy='semantic',
            num_thetas=num_thetas,
            ect_resolution=resolution,
            cache_ect=False
        )
        
        sample = dataset[0]
        
        # Part ECTs: (num_parts, num_thetas, resolution)
        self.assertEqual(sample['part_ects'].dim(), 3)
        self.assertEqual(sample['part_ects'].shape[0], sample['num_parts'])
        self.assertEqual(sample['part_ects'].shape[1], num_thetas)
        self.assertEqual(sample['part_ects'].shape[2], resolution)
        
        # Whole ECT: (num_thetas, resolution)
        self.assertEqual(sample['whole_ect'].dim(), 2)
        self.assertEqual(sample['whole_ect'].shape[0], num_thetas)
        self.assertEqual(sample['whole_ect'].shape[1], resolution)
        
        print(f"✓ ECT shapes correct for {num_thetas} directions, {resolution} resolution")
    
    def test_ect_normalization(self):
        """Test that ECT values are properly normalized to [0, 1]."""
        dataset = CompositionalECTDataset(
            dataset_name=self.config['dataset']['name'],
            split=self.config['dataset']['split'],
            segmentation_strategy='semantic',
            num_thetas=self.config['ect']['num_thetas'],
            ect_resolution=self.config['ect']['ect_resolution'],
            cache_ect=False,
            normalize=self.config['ect']['normalize']
        )
        
        sample = dataset[0]
        
        # Check part ECTs are in [0, 1]
        part_ects = sample['part_ects']
        self.assertGreaterEqual(part_ects.min().item(), 0.0)
        self.assertLessEqual(part_ects.max().item(), 1.0)
        
        # Check whole ECT is in [0, 1]
        whole_ect = sample['whole_ect']
        self.assertGreaterEqual(whole_ect.min().item(), 0.0)
        self.assertLessEqual(whole_ect.max().item(), 1.0)
        
        print(f"✓ ECT normalization validated")
        print(f"  Part ECTs range: [{part_ects.min():.4f}, {part_ects.max():.4f}]")
        print(f"  Whole ECT range: [{whole_ect.min():.4f}, {whole_ect.max():.4f}]")
    
    def test_feature_extraction(self):
        """Test that structural features are properly extracted."""
        dataset = CompositionalECTDataset(
            dataset_name=self.config['dataset']['name'],
            split=self.config['dataset']['split'],
            segmentation_strategy='semantic',
            num_thetas=self.config['ect']['num_thetas'],
            ect_resolution=self.config['ect']['ect_resolution'],
            cache_ect=False
        )
        
        sample = dataset[0]
        features = sample['part_features']
        
        # Features shape: (num_parts, feature_dim)
        # Feature dim = 10 (size_fraction + bbox_dims + aspect_ratios + position + volume)
        self.assertEqual(features.dim(), 2)
        self.assertEqual(features.shape[0], sample['num_parts'])
        self.assertEqual(features.shape[1], 10)
        
        # Check feature ranges (most should be [0, 1] or [-1, 1])
        self.assertGreaterEqual(features[:, 0].min().item(), 0.0)  # size_fraction
        self.assertLessEqual(features[:, 0].max().item(), 1.0)
        
        print(f"✓ Feature extraction validated")
        print(f"  Feature shape: {features.shape}")
        print(f"  Size fractions: {features[:, 0].tolist()}")
    
    def test_kmeans_segmentation(self):
        """Test k-means segmentation produces expected number of clusters."""
        num_clusters = self.config['segmentation'].get('num_clusters', 4)
        
        dataset = CompositionalECTDataset(
            dataset_name=self.config['dataset']['name'],
            split=self.config['dataset']['split'],
            segmentation_strategy='kmeans',
            num_clusters=num_clusters,
            num_thetas=self.config['ect']['num_thetas'],
            ect_resolution=self.config['ect']['ect_resolution'],
            cache_ect=False
        )
        
        sample = dataset[0]
        
        # K-means should produce exactly num_clusters segments
        self.assertEqual(sample['num_parts'], num_clusters)
        
        print(f"✓ K-means segmentation validated")
        print(f"  Requested clusters: {num_clusters}")
        print(f"  Actual parts: {sample['num_parts']}")
    
    def test_collate_function(self):
        """Test the custom collate function with variable-size batches."""
        dataset = CompositionalECTDataset(
            dataset_name=self.config['dataset']['name'],
            split=self.config['dataset']['split'],
            segmentation_strategy='semantic',
            num_thetas=self.config['ect']['num_thetas'],
            ect_resolution=self.config['ect']['ect_resolution'],
            cache_ect=False
        )
        
        # Get a batch of different samples
        batch = [dataset[i] for i in range(4)]
        collated = collate_compositional_batch(batch)
        
        # Check collated structure
        self.assertIn('part_ects', collated)
        self.assertIn('part_features', collated)
        self.assertIn('masks', collated)
        self.assertIn('whole_ects', collated)
        self.assertIn('num_parts', collated)
        self.assertIn('class_labels', collated)
        
        batch_size = len(batch)
        max_parts = max(s['num_parts'] for s in batch)
        
        # Check shapes
        self.assertEqual(collated['part_ects'].shape[0], batch_size)
        self.assertEqual(collated['part_ects'].shape[1], max_parts)
        self.assertEqual(collated['part_features'].shape[0], batch_size)
        self.assertEqual(collated['part_features'].shape[1], max_parts)
        self.assertEqual(collated['masks'].shape, (batch_size, max_parts))
        self.assertEqual(collated['whole_ects'].shape[0], batch_size)
        self.assertEqual(collated['num_parts'].shape[0], batch_size)
        self.assertEqual(collated['class_labels'].shape[0], batch_size)
        
        # Check masks
        for i, sample in enumerate(batch):
            n_parts = sample['num_parts']
            self.assertTrue(collated['masks'][i, :n_parts].all())
            self.assertFalse(collated['masks'][i, n_parts:].any())
        
        print(f"✓ Collate function validated")
        print(f"  Batch size: {batch_size}")
        print(f"  Max parts: {max_parts}")
        print(f"  Padded part_ects shape: {collated['part_ects'].shape}")
    
    def test_caching(self):
        """Test that caching works correctly."""
        dataset = CompositionalECTDataset(
            dataset_name=self.config['dataset']['name'],
            split=self.config['dataset']['split'],
            segmentation_strategy='semantic',
            num_thetas=self.config['ect']['num_thetas'],
            ect_resolution=self.config['ect']['ect_resolution'],
            cache_ect=True
        )
        
        # First access (should compute)
        sample1 = dataset[0]
        self.assertIn(0, dataset.ect_cache)
        
        # Second access (should retrieve from cache)
        sample2 = dataset[0]
        self.assertTrue(torch.equal(sample1['whole_ect'], sample2['whole_ect']))
        
        print(f"✓ Caching validated")
        print(f"  Cache size: {len(dataset.ect_cache)}")
    
    def test_multiple_samples(self):
        """Test loading multiple samples to ensure consistency."""
        dataset = CompositionalECTDataset(
            dataset_name=self.config['dataset']['name'],
            split=self.config['dataset']['split'],
            segmentation_strategy='semantic',
            num_thetas=self.config['ect']['num_thetas'],
            ect_resolution=self.config['ect']['ect_resolution'],
            cache_ect=False
        )
        
        num_samples = min(5, len(dataset))
        
        for i in range(num_samples):
            sample = dataset[i]
            
            # Basic validity checks
            self.assertGreater(sample['num_parts'], 0)
            self.assertEqual(sample['part_ects'].shape[0], sample['num_parts'])
            self.assertGreaterEqual(sample['whole_ect'].min().item(), 0.0)
            self.assertLessEqual(sample['whole_ect'].max().item(), 1.0)
        
        print(f"✓ Multiple samples validated ({num_samples} samples)")
    
    def test_ect_scale_consistency(self):
        """Test that ECT scale is consistent across parts and whole."""
        dataset = CompositionalECTDataset(
            dataset_name=self.config['dataset']['name'],
            split=self.config['dataset']['split'],
            segmentation_strategy='semantic',
            num_thetas=self.config['ect']['num_thetas'],
            ect_resolution=self.config['ect']['ect_resolution'],
            cache_ect=False
        )
        
        sample = dataset[0]
        
        # ECT scale should be positive
        self.assertGreater(sample['ect_scale'], 0.0)
        
        # ECT radius should be positive
        self.assertGreater(sample['ect_radius'], 0.0)
        
        print(f"✓ ECT scale consistency validated")
        print(f"  ECT radius: {sample['ect_radius']:.4f}")
        print(f"  ECT scale: {sample['ect_scale']:.4f}")


class TestDataLoaderIntegration(unittest.TestCase):
    """Test integration with PyTorch DataLoader."""
    
    def test_dataloader_iteration(self):
        """Test that dataset works with PyTorch DataLoader."""
        from torch.utils.data import DataLoader
        
        dataset = CompositionalECTDataset(
            dataset_name=self.config['dataset']['name'],
            split=self.config['dataset']['split'],
            segmentation_strategy='semantic',
            num_thetas=self.config['ect']['num_thetas'],
            ect_resolution=self.config['ect']['ect_resolution'],
            cache_ect=False
        )
        
        dataloader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=True,
            collate_fn=collate_compositional_batch,
            num_workers=0  # Set to 0 for testing
        )
        
        # Get first batch
        batch = next(iter(dataloader))
        
        self.assertIn('part_ects', batch)
        self.assertIn('whole_ects', batch)
        self.assertEqual(batch['part_ects'].shape[0], 4)
        
        print(f"✓ DataLoader integration validated")
        print(f"  Batch shape: {batch['part_ects'].shape}")


if __name__ == '__main__':
    # Run tests with verbose output
    unittest.main(verbosity=2)
