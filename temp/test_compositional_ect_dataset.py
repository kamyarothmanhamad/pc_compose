"""
Test script for the compositional ECT data pipeline.
"""

import sys
import torch
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader
import sys
sys.path.append('..')

from compositional_ect_dataset import CompositionalECTDataset, collate_compositional_batch


def test_dataset_basic():
    """Test basic dataset functionality."""
    print("=" * 70)
    print("Test 1: Basic Dataset Loading")
    print("=" * 70)
    
    dataset = CompositionalECTDataset(
        dataset_name='shapenet',
        data_root='/home/zh/ect/Pointnet_Pointnet2_pytorch/data/shapenetcore_partanno_segmentation_benchmark_v0_normal',
        split='train',
        segmentation_strategy='semantic',
        num_thetas=32,
        ect_resolution=32,
        normalize=True,
        cache_ect=False,  # Don't cache for testing
        npoints=1024
    )
    
    print(f"\nDataset size: {len(dataset)}")
    
    # Get a single sample
    sample = dataset[0]
    
    print(f"\nSample 0 structure:")
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape} ({value.dtype})")
        else:
            print(f"  {key}: {value}")
    
    print("\n✓ Test 1 passed")
    return dataset


def test_dataloader():
    """Test DataLoader with custom collate function."""
    print("\n" + "=" * 70)
    print("Test 2: DataLoader with Batching")
    print("=" * 70)
    
    dataset = CompositionalECTDataset(
        dataset_name='shapenet',
        data_root='/home/zh/ect/Pointnet_Pointnet2_pytorch/data/shapenetcore_partanno_segmentation_benchmark_v0_normal',
        split='train',
        segmentation_strategy='semantic',
        num_thetas=32,
        ect_resolution=32,
        normalize=True,
        cache_ect=False,
        npoints=1024,
        num_clusters=4  # K-means with 4 clusters
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=collate_compositional_batch,
        num_workers=0
    )
    
    # Get one batch
    batch = next(iter(dataloader))
    
    print(f"\nBatch structure:")
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape} ({value.dtype})")
        else:
            print(f"  {key}: {value}")
    
    # Verify masks work correctly
    print(f"\nMask validation:")
    for i in range(batch['masks'].shape[0]):
        num_real_parts = batch['masks'][i].sum().item()
        expected_parts = batch['num_parts'][i].item()
        print(f"  Sample {i}: {num_real_parts} real parts (expected {expected_parts})")
        assert num_real_parts == expected_parts, "Mask mismatch!"
    
    print("\n✓ Test 2 passed")
    return dataloader


def test_different_segmentations():
    """Test different segmentation strategies."""
    print("\n" + "=" * 70)
    print("Test 3: Different Segmentation Strategies")
    print("=" * 70)
    
    strategies = [
        ('semantic', {}),
        ('kmeans', {'num_clusters': 4}),
        ('kmeans', {'num_clusters': 8}),
        ('spatial_grid', {'grid_size': 0.3})
    ]
    
    data_root = '/home/zh/ect/Pointnet_Pointnet2_pytorch/data/shapenetcore_partanno_segmentation_benchmark_v0_normal'
    
    for strategy, kwargs in strategies:
        print(f"\nTesting {strategy} with {kwargs}...")
        
        dataset = CompositionalECTDataset(
            dataset_name='shapenet',
            data_root=data_root,
            split='train',
            segmentation_strategy=strategy,
            num_thetas=16,
            ect_resolution=16,
            normalize=True,
            cache_ect=False,
            npoints=1024,
            **kwargs
        )
        
        sample = dataset[0]
        print(f"  Result: {sample['num_parts']} parts")
        print(f"  Part ECTs shape: {sample['part_ects'].shape}")
        print(f"  Part features shape: {sample['part_features'].shape}")
    
    print("\n✓ Test 3 passed")


def visualize_sample(dataset, idx=0):
    """Visualize ECTs from a sample."""
    print("\n" + "=" * 70)
    print("Test 4: Visualize Sample ECTs")
    print("=" * 70)
    
    sample = dataset[idx]
    num_parts = sample['num_parts']
    
    print(f"\nVisualizing sample {idx} with {num_parts} parts")
    
    # Create figure
    fig, axes = plt.subplots(1, num_parts + 1, figsize=(4 * (num_parts + 1), 4))
    
    if num_parts == 0:
        print("No parts to visualize")
        return
    
    # Plot each part ECT
    for i in range(num_parts):
        ect = sample['part_ects'][i].numpy()
        axes[i].imshow(ect.T, aspect='auto', cmap='viridis')
        axes[i].set_title(f'Part {i}')
        axes[i].set_xlabel('Direction')
        axes[i].set_ylabel('Height')
    
    # Plot whole ECT
    whole_ect = sample['whole_ect'].numpy()
    axes[num_parts].imshow(whole_ect.T, aspect='auto', cmap='viridis')
    axes[num_parts].set_title('Whole Object')
    axes[num_parts].set_xlabel('Direction')
    axes[num_parts].set_ylabel('Height')
    
    plt.tight_layout()
    plt.savefig('test_ect_visualization.png', dpi=150, bbox_inches='tight')
    print("\n✓ Visualization saved to test_ect_visualization.png")
    plt.close()


def test_caching():
    """Test ECT caching functionality."""
    print("\n" + "=" * 70)
    print("Test 5: ECT Caching")
    print("=" * 70)
    
    import time
    
    dataset = CompositionalECTDataset(
        dataset_name='shapenet',
        data_root='/home/zh/ect/Pointnet_Pointnet2_pytorch/data/shapenetcore_partanno_segmentation_benchmark_v0_normal',
        split='train',
        segmentation_strategy='semantic',
        num_thetas=64,
        ect_resolution=64,
        normalize=True,
        cache_ect=True,
        npoints=2048
    )
    
    # First access (should compute)
    start = time.time()
    sample1 = dataset[0]
    time1 = time.time() - start
    
    # Second access (should be cached)
    start = time.time()
    sample2 = dataset[0]
    time2 = time.time() - start
    
    print(f"\nFirst access: {time1:.4f}s")
    print(f"Second access (cached): {time2:.4f}s")
    print(f"Speedup: {time1/time2:.2f}x")
    
    # Verify they're the same
    assert torch.allclose(sample1['whole_ect'], sample2['whole_ect']), "Cached data mismatch!"
    
    print("\n✓ Test 5 passed")


if __name__ == '__main__':
    # Run tests
    dataset = test_dataset_basic()
    test_dataloader()
    test_different_segmentations()
    visualize_sample(dataset, idx=0)
    test_caching()
    
    print("\n" + "=" * 70)
    print("All tests passed! ✓")
    print("=" * 70)
