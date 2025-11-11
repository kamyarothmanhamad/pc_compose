"""
Training script for compositional ECT reconstruction.

Changes from original run.py:
1. Uses CompositionalECTDataset instead of ModelNet
2. Different data loader and collate function
3. MSE/L1 loss instead of CrossEntropyLoss
4. Reconstruction metrics instead of accuracy
5. Modified training loop to handle batches with masks
"""

import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
from torch.utils.data import DataLoader
from tqdm import tqdm, trange
import numpy as np

# Add parent directories to path to find data_pipeline and compositional_classifier
# Current file: .../pc_compose/DeepSets/PointClouds/compositional_run.py
# Need to add: .../pc_compose (2 levels up from this file)
current_file_dir = os.path.dirname(os.path.abspath(__file__))
pc_compose_dir = os.path.abspath(os.path.join(current_file_dir, '../..'))
sys.path.insert(0, pc_compose_dir)

print(f"DEBUG: Added to path: {pc_compose_dir}")
print(f"DEBUG: sys.path[0] = {sys.path[0]}")

import compositional_classifier
from compositional_ect_dataset import CompositionalECTDataset, collate_compositional_batch


#################### Settings ##############################
# ORIGINAL (commented out):
# num_epochs = 1000
# batch_size = 64
# downsample = 10    # For 5000 points use 2, for 1000 use 10, for 100 use 100
# network_dim = 256  # For 5000 points use 512, for 1000 use 256, for 100 use 256
# num_repeats = 5    # Number of times to repeat the experiment
# data_path = 'ModelNet40_cloud.h5'

# NEW settings for compositional ECT:
num_epochs = 200
batch_size = 32
network_dim = 256 # 256
num_thetas = 64
ect_resolution = 64
ect_embed_dim = 128
structural_feature_dim = 10
num_repeats = 1  # Start with 1 for testing
learning_rate = 1e-3
weight_decay = 1e-5 

# Dataset settings
data_root = '/home/zh/ect/Pointnet_Pointnet2_pytorch/data/shapenetcore_partanno_segmentation_benchmark_v0_normal'
segmentation_strategy = 'kmeans'  # or 'kmeans', 'spatial_grid'
npoints = 2048

# Training settings
save_dir = 'outputs/compositional_ect'
os.makedirs(save_dir, exist_ok=True)
debug_vis_dir = os.path.join(save_dir, 'debug_parts')
os.makedirs(debug_vis_dir, exist_ok=True)
#################### Settings ##############################


class CompositionalECTTrainer(object):
    """
    Trainer for compositional ECT reconstruction.
    
    Changes from original PointCloudTrainer:
    1. Different data loader (CompositionalECTDataset)
    2. Different model (CompositionalECTModel)
    3. Different loss (MSE instead of CrossEntropy)
    4. Different metrics (reconstruction error instead of accuracy)
    """
    
    def __init__(self):
        # ORIGINAL (commented out):
        # self.model_fetcher = modelnet.ModelFetcher(
        #     data_path, batch_size, downsample,
        #     do_standardize=True, do_augmentation=True
        # )
        # self.D = classifier.DTanh(network_dim, pool='max1').cuda()
        # self.L = nn.CrossEntropyLoss().cuda()
        
        # NEW: Data loaders for train and test
        print("Loading training dataset...")
        self.train_dataset = CompositionalECTDataset(
            dataset_name='shapenet',
            data_root=data_root,
            split='train',
            segmentation_strategy=segmentation_strategy,
            num_thetas=num_thetas,
            ect_resolution=ect_resolution,
            normalize=True,
            cache_ect=True,  # Cache for speed
            npoints=npoints
        )
        
        print("Loading test dataset...")
        self.test_dataset = CompositionalECTDataset(
            dataset_name='shapenet',
            data_root=data_root,
            split='test',
            segmentation_strategy=segmentation_strategy,
            num_thetas=num_thetas,
            ect_resolution=ect_resolution,
            normalize=True,
            cache_ect=True,
            npoints=npoints
        )
        
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_compositional_batch,
            num_workers=0,
            drop_last=True
        )
        
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_compositional_batch,
            num_workers=0
        )
        
        # NEW: Setup compositional ECT model
        self.D = compositional_classifier.CompositionalECTModel(
            d_dim=network_dim,
            num_thetas=num_thetas,
            ect_resolution=ect_resolution,
            ect_embed_dim=ect_embed_dim,
            structural_feature_dim=structural_feature_dim,
            pool='max1',
            ect_encoder_mode='cnn'
        ).cuda()
        
        # NEW: Reconstruction loss (MSE or L1)
        self.L_mse = nn.MSELoss().cuda()
        self.L_l1 = nn.L1Loss().cuda()
        
        # Optimizer (similar to original)
        self.optimizer = optim.Adam(
            [{'params': self.D.parameters()}],
            lr=learning_rate,
            weight_decay=weight_decay,
            eps=1e-3
        )
        
        # Scheduler (similar to original)
        self.scheduler = optim.lr_scheduler.MultiStepLR(
            self.optimizer,
            milestones=list(range(50, num_epochs, 50)),
            gamma=0.5
        )
    
    def train(self):
        """Training loop."""
        self.D.train()
        
        best_test_loss = float('inf')
        
        # DEBUG: Check first batch ECT ranges
        first_batch_checked = False
        
        for epoch in trange(num_epochs, desc="Epochs"):
            epoch_loss = 0.0
            epoch_mse = 0.0
            epoch_l1 = 0.0
            num_batches = 0

            # ORIGINAL (commented out):
            # train_data = self.model_fetcher.train_data(loss_val)
            # for x, _, y in train_data:
            #     X = Variable(torch.cuda.FloatTensor(x))
            #     Y = Variable(torch.cuda.LongTensor(y))
            #     self.optimizer.zero_grad()
            #     f_X = self.D(X)
            #     loss = self.L(f_X, Y)
            #     loss.backward()
            #     ...

            # ORIGINAL (commented out):
            # train_data = self.model_fetcher.train_data(loss_val)
            # for x, _, y in train_data:
            #     X = Variable(torch.cuda.FloatTensor(x))
            #     Y = Variable(torch.cuda.LongTensor(y))
            #     self.optimizer.zero_grad()
            #     f_X = self.D(X)
            #     loss = self.L(f_X, Y)
            #     loss.backward()
            #     ...
            
            # NEW: Iterate over compositional ECT batches
            train_loader = tqdm(
                self.train_loader,
                desc=f'Epoch {epoch+1}/{num_epochs}',
                leave=False
            )
            
            for batch_idx, batch in enumerate(train_loader):
                # Move batch to GPU
                part_ects = batch['part_ects'].cuda()
                part_features = batch['part_features'].cuda()
                masks = batch['masks'].cuda()
                whole_ects = batch['whole_ects'].cuda()


                # Inspect a few part ECTs
                if epoch == 0 and batch_idx < 2:  # keep small to avoid slowdown
                    with torch.no_grad():
                        b0 = 0  # first item in batch
                        valid = masks[b0].nonzero(as_tuple=True)[0]
                        tqdm.write(f'Batch {batch_idx}: sample {b0} has {len(valid)} valid parts')
                        for pidx in valid[:3]:  # show up to 3 parts
                            ect = part_ects[b0, pidx]  # (num_thetas, resolution)
                            m, M = ect.min().item(), ect.max().item()
                            mu, sd = ect.mean().item(), ect.std().item()
                            tqdm.write(f'  part {pidx.item():02d}: min={m:.4f} max={M:.4f} mean={mu:.4f} std={sd:.4f}')

                            # Optional: save a heatmap
                            try:
                                import matplotlib.pyplot as plt
                                arr = ect.detach().cpu().numpy()
                                plt.figure(figsize=(3, 3))
                                plt.imshow(arr, cmap='viridis', origin='lower', aspect='auto')
                                plt.colorbar(fraction=0.046, pad=0.04)
                                out_path = os.path.join(
                                    debug_vis_dir,
                                    f'epoch{epoch:03d}_batch{batch_idx:03d}_part{pidx.item():02d}.png'
                                )
                                plt.title(f'part {pidx.item()}')
                                plt.tight_layout()
                                plt.savefig(out_path, dpi=150)
                                plt.close()
                            except Exception as e:
                                tqdm.write(f'  (skipped image save: {e})')

                        # Optional: dump raw tensors for later inspection
                        torch.save(
                            {
                                'part_ects': part_ects[b0, valid].detach().cpu(),
                                'part_features': part_features[b0, valid].detach().cpu(),
                                'whole_ect': whole_ects[b0].detach().cpu(),
                            },
                            os.path.join(debug_vis_dir, f'epoch{epoch:03d}_batch{batch_idx:03d}_sample{b0}.pt'))


                
                # DEBUG: Check ECT value ranges on first batch
                if not first_batch_checked:
                    tqdm.write("\n" + "="*70)
                    tqdm.write("DEBUG: ECT value statistics (first batch)")
                    tqdm.write("="*70)
                    tqdm.write(f"Part ECTs:")
                    tqdm.write(f"  min: {part_ects.min():.6f}")
                    tqdm.write(f"  max: {part_ects.max():.6f}")
                    tqdm.write(f"  mean: {part_ects.mean():.6f}")
                    tqdm.write(f"  std: {part_ects.std():.6f}")
                    tqdm.write(f"\nWhole ECTs:")
                    tqdm.write(f"  min: {whole_ects.min():.6f}")
                    tqdm.write(f"  max: {whole_ects.max():.6f}")
                    tqdm.write(f"  mean: {whole_ects.mean():.6f}")
                    tqdm.write(f"  std: {whole_ects.std():.6f}")
                    tqdm.write("="*70 + "\n")
                    first_batch_checked = True
                
                # Forward pass
                self.optimizer.zero_grad()
                reconstructed_ects = self.D(part_ects, part_features, masks)
                
                # DEBUG: Check reconstruction on first batch
                if batch_idx == 0 and epoch == 0:
                    tqdm.write(f"\nReconstructed ECTs:")
                    tqdm.write(f"  min: {reconstructed_ects.min():.6f}")
                    tqdm.write(f"  max: {reconstructed_ects.max():.6f}")
                    tqdm.write(f"  mean: {reconstructed_ects.mean():.6f}")
                    tqdm.write(f"  std: {reconstructed_ects.std():.6f}\n")
                
                # Compute loss
                loss_mse = self.L_mse(reconstructed_ects, whole_ects)
                loss_l1 = self.L_l1(reconstructed_ects, whole_ects)
                loss = loss_mse + 0.1 * loss_l1  # Combined loss
                
                # DEBUG: Print loss components on first batch
                if batch_idx == 0 and epoch == 0:
                    tqdm.write(f"Loss components:")
                    tqdm.write(f"  MSE: {loss_mse.item():.6f}")
                    tqdm.write(f"  L1: {loss_l1.item():.6f}")
                    tqdm.write(f"  Total: {loss.item():.6f}\n")
                
                # Backward pass
                loss.backward()
                compositional_classifier.clip_grad(self.D, 5)
                self.optimizer.step()
                
                # Track metrics
                epoch_loss += loss.item()
                epoch_mse += loss_mse.item()
                epoch_l1 += loss_l1.item()
                num_batches += 1
                
                # Update progress bar
                train_loader.set_description(
                    f'Epoch {epoch+1}/{num_epochs} | Loss: {loss.item():.4f}'
                )
            
            # Scheduler step
            self.scheduler.step()
            
            # Print epoch statistics
            avg_loss = epoch_loss / num_batches
            avg_mse = epoch_mse / num_batches
            avg_l1 = epoch_l1 / num_batches
            # CHANGED: Test EVERY epoch instead of every 10
            # This helps detect overfitting early
            if (epoch + 1) % 1 == 0:  # Check every epoch
                # Test evaluation
                test_loss = self.test()
                
                tqdm.write(
                    f'Epoch {epoch+1}/{num_epochs} | '
                    f'Train Loss: {avg_loss:.4f} | '
                    f'Test Loss: {test_loss:.4f} | '
                    f'Gap: {test_loss - avg_loss:.4f}'  # ← This is KEY!
                )
                
                # WARNING: Check for overfitting
                if test_loss > avg_loss * 1.5:  # Test loss > 1.5x train loss
                    tqdm.write(f'  WARNING: Possible overfitting detected!')
                
                # Save best model
                if test_loss < best_test_loss:
                    best_test_loss = test_loss
                    torch.save(
                        self.D.state_dict(),
                        os.path.join(save_dir, 'best_model.pth')
                    )
                    tqdm.write(f'  → Saved best model (test loss: {test_loss:.4f})')
    
    def test(self):
        """Test/validation loop."""
        self.D.eval()
        
        total_loss = 0.0
        total_mse = 0.0
        total_l1 = 0.0
        num_batches = 0
        
        # ORIGINAL (commented out):
        # for x, _, y in self.model_fetcher.test_data():
        #     X = Variable(torch.cuda.FloatTensor(x))
        #     Y = Variable(torch.cuda.LongTensor(y))
        #     f_X = self.D(X)
        #     sum_acc += (f_X.max(dim=1)[1] == Y).float().sum()
        
        # NEW: Test on compositional ECT data
        with torch.no_grad():
            for batch in self.test_loader:
                part_ects = batch['part_ects'].cuda()
                part_features = batch['part_features'].cuda()
                masks = batch['masks'].cuda()
                whole_ects = batch['whole_ects'].cuda()
                
                # Forward pass
                reconstructed_ects = self.D(part_ects, part_features, masks)
                
                # Compute metrics
                loss_mse = self.L_mse(reconstructed_ects, whole_ects)
                loss_l1 = self.L_l1(reconstructed_ects, whole_ects)
                loss = loss_mse + 0.1 * loss_l1
                
                total_loss += loss.item()
                total_mse += loss_mse.item()
                total_l1 += loss_l1.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        avg_mse = total_mse / num_batches
        avg_l1 = total_l1 / num_batches
        
        # ORIGINAL: print('Final Test Accuracy: {0:0.3f}'.format(test_acc))
        # NEW:
        print(f'Test Loss: {avg_loss:.4f} | MSE: {avg_mse:.4f} | L1: {avg_l1:.4f}')
        
        self.D.train()  # Switch back to train mode
        
        return avg_loss


if __name__ == "__main__":
    # ORIGINAL (commented out):
    # test_accs = []
    # for i in range(num_repeats):
    #     print('='*30 + ' Start Run {0}/{1} '.format(i+1, num_repeats) + '='*30)
    #     t = PointCloudTrainer()
    #     t.train()
    #     acc = t.test()
    #     test_accs.append(acc)
    #     ...
    
    # NEW: Train compositional ECT model
    test_losses = []
    
    for i in range(num_repeats):
        print('=' * 70)
        print(f' Start Run {i+1}/{num_repeats} ')
        print('=' * 70)
        
        trainer = CompositionalECTTrainer()
        trainer.train()
        final_loss = trainer.test()
        test_losses.append(final_loss)
        
        print('=' * 70)
        print(f' Finish Run {i+1}/{num_repeats} ')
        print('=' * 70)
    
    print('\n')
    if num_repeats > 1:
        print(f'Average Test Loss: {np.mean(test_losses):.4f} ± {np.std(test_losses):.4f}')
    else:
        print(f'Final Test Loss: {test_losses[0]:.4f}')
