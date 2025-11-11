"""
Preprocess dataset: compute and save all ECTs to disk.
This is optional - only use if online computation is too slow.
"""

import os
import h5py
import numpy as np
from tqdm import tqdm
import torch

from compositional_ect_dataset import CompositionalECTDataset


def preprocess_and_save(
    dataset_name='shapenet',
    data_root=None,
    split='train',
    segmentation_strategy='semantic',
    num_thetas=64,
    ect_resolution=64,
    output_file=None,
    **segmentation_kwargs
):
    """
    Precompute all ECTs and save to HDF5 file.
    
    Parameters
    ----------
    output_file : str
        Path to save HDF5 file (e.g., 'shapenet_semantic_ects.h5')
    """
    # Create dataset (without caching since we're saving)
    dataset = CompositionalECTDataset(
        dataset_name=dataset_name,
        data_root=data_root,
        split=split,
        segmentation_strategy=segmentation_strategy,
        num_thetas=num_thetas,
        ect_resolution=ect_resolution,
        normalize=True,
        cache_ect=False,  # Don't cache in memory
        **segmentation_kwargs
    )
    
    if output_file is None:
        output_file = f'{dataset_name}_{split}_{segmentation_strategy}_ects.h5'
    
    print(f"\nPreprocessing {len(dataset)} samples...")
    print(f"Saving to: {output_file}")
    
    # Collect all samples
    all_samples = []
    for idx in tqdm(range(len(dataset)), desc="Computing ECTs"):
        sample = dataset[idx]
        all_samples.append(sample)
    
    # Save to HDF5
    with h5py.File(output_file, 'w') as f:
        # Store dataset metadata
        f.attrs['dataset_name'] = dataset_name
        f.attrs['split'] = split
        f.attrs['segmentation_strategy'] = segmentation_strategy
        f.attrs['num_thetas'] = num_thetas
        f.attrs['ect_resolution'] = ect_resolution
        f.attrs['num_samples'] = len(all_samples)
        
        # Store each sample
        for idx, sample in enumerate(tqdm(all_samples, desc="Saving to disk")):
            grp = f.create_group(f'sample_{idx}')
            grp.create_dataset('part_ects', data=sample['part_ects'].numpy())
            grp.create_dataset('part_features', data=sample['part_features'].numpy())
            grp.create_dataset('whole_ect', data=sample['whole_ect'].numpy())
            grp.attrs['num_parts'] = sample['num_parts']
            grp.attrs['class_label'] = sample['class_label']
    
    print(f"\n✓ Saved {len(all_samples)} samples to {output_file}")
    print(f"File size: {os.path.getsize(output_file) / 1e9:.2f} GB")


class PrecomputedECTDataset:
    """Load precomputed ECTs from HDF5 file."""
    
    def __init__(self, h5_file):
        self.h5_file = h5_file
        self.file = h5py.File(h5_file, 'r')
        self.num_samples = self.file.attrs['num_samples']
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        grp = self.file[f'sample_{idx}']
        return {
            'part_ects': torch.from_numpy(grp['part_ects'][:]),
            'part_features': torch.from_numpy(grp['part_features'][:]),
            'whole_ect': torch.from_numpy(grp['whole_ect'][:]),
            'num_parts': grp.attrs['num_parts'],
            'class_label': grp.attrs['class_label'],
            'sample_idx': idx
        }


if __name__ == '__main__':
    # Example: preprocess ShapeNet train set with semantic segmentation
    preprocess_and_save(
        dataset_name='shapenet',
        data_root='/home/zh/ect/Pointnet_Pointnet2_pytorch/data/shapenetcore_partanno_segmentation_benchmark_v0_normal',
        split='val',
        segmentation_strategy='semantic',
        num_thetas=64,
        ect_resolution=64,
        output_file='shapenet_val_semantic_ects.h5'
    )
