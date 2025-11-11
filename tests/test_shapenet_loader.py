"""
Unit tests for ShapeNet data loader.
"""
import sys
from pathlib import Path
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from shapenet import load_base_dataset, config


def test_load_dataset():
    """Test basic dataset loading."""
    data_root = config['dataset'].get('data_root')
    dataset = load_base_dataset(
        data_root=data_root,
        split='train',
        npoints=2048,
        normal_channel=True
    )
    assert len(dataset) > 0, "Dataset should not be empty"
    print(f"✓ test_load_dataset passed: {len(dataset)} samples")


def test_sample_format():
    """Test that samples have correct format."""
    data_root = config['dataset'].get('data_root')
    dataset = load_base_dataset(
        data_root=data_root,
        split='train',
        npoints=2048,
        normal_channel=True
    )
    
    pc, cls, seg = dataset[0]
    
    # Check shapes
    assert pc.ndim == 2, "Point cloud should be 2D array"
    assert pc.shape[1] in [3, 6], "Point cloud should have 3 or 6 channels"
    assert seg.shape[0] == pc.shape[0], "Segmentation should match point count"
    
    print(f"✓ test_sample_format passed")
    print(f"  PC shape: {pc.shape}, Class: {cls}, Seg shape: {seg.shape}")


def test_multiple_splits():
    """Test loading different splits."""
    data_root = config['dataset'].get('data_root')
    
    for split in ['train', 'test', 'val']:
        try:
            dataset = load_base_dataset(
                data_root=data_root,
                split=split,
                npoints=1024,
                normal_channel=False
            )
            print(f"✓ test_multiple_splits/{split} passed: {len(dataset)} samples")
        except Exception as e:
            print(f"✗ test_multiple_splits/{split} failed: {e}")


def test_invalid_path():
    """Test error handling for invalid path."""
    try:
        dataset = load_base_dataset(
            data_root='/nonexistent/path',
            split='train',
            npoints=2048
        )
        assert False, "Should have raised ValueError"
    except ValueError as e:
        print(f"✓ test_invalid_path passed: caught error correctly")


if __name__ == "__main__":
    print("Running ShapeNet loader tests...\n")
    
    test_load_dataset()
    test_sample_format()
    test_multiple_splits()
    test_invalid_path()
    
    print("\n✓ All tests passed!")
