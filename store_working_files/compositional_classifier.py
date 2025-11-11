"""
Modified DeepSets classifier for compositional ECT reconstruction.

Changes from original:
1. Added ECT encoder to process 2D ECT images
2. Modified PermEqui layers to accept masks for variable parts
3. Changed input from points (xyz) to parts (ECT + features)
4. Replaced classification head with ECT reconstruction decoder
5. Added support for variable number of parts per sample
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
import torch.autograd as autograd
import h5py
import pdb
from tqdm import tqdm, trange


# ============================================================================
# ECT ENCODER MODULE (NEW)
# ============================================================================

class ECTEncoder(nn.Module):
    """
    Encode 2D ECT image (num_thetas, resolution) to a feature vector.
    
    Two options:
    - CNN-based: Treats ECT as image, uses conv layers
    - MLP-based: Flattens ECT, uses fully connected layers
    """
    
    def __init__(self, num_thetas, resolution, embed_dim, mode='cnn'):
        super(ECTEncoder, self).__init__()
        self.num_thetas = num_thetas
        self.resolution = resolution
        self.embed_dim = embed_dim
        self.mode = mode
        
        if mode == 'cnn':
            # CNN-based encoder
            self.conv_layers = nn.Sequential(
                # Input: (1, num_thetas, resolution)
                nn.Conv2d(1, 32, kernel_size=3, padding=1),
                nn.ELU(inplace=True),
                nn.MaxPool2d(2),
                # (32, num_thetas/2, resolution/2)
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.ELU(inplace=True),
                nn.MaxPool2d(2),
                # (64, num_thetas/4, resolution/4)
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.ELU(inplace=True),
                nn.AdaptiveAvgPool2d((4, 4))
                # (128, 4, 4)
            )
            self.fc = nn.Sequential(
                nn.Linear(128 * 4 * 4, 512),
                nn.ELU(inplace=True),
                nn.Linear(512, embed_dim)
            )
        
        elif mode == 'mlp':
            # MLP-based encoder (simpler, flattens ECT)
            self.fc = nn.Sequential(
                nn.Linear(num_thetas * resolution, 512),
                nn.ELU(inplace=True),
                nn.Linear(512, 512),
                nn.ELU(inplace=True),
                nn.Linear(512, embed_dim)
            )
        
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'cnn' or 'mlp'.")
    
    def forward(self, ect):
        """
        Parameters
        ----------
        ect : torch.Tensor
            Shape (batch_size, num_parts, num_thetas, resolution)
        
        Returns
        -------
        torch.Tensor
            Shape (batch_size, num_parts, embed_dim)
        """
        batch_size, num_parts, num_thetas, resolution = ect.shape
        
        # Reshape to (batch_size * num_parts, 1, num_thetas, resolution)
        ect_reshaped = ect.view(batch_size * num_parts, 1, num_thetas, resolution)
        
        if self.mode == 'cnn':
            # Apply conv layers
            conv_out = self.conv_layers(ect_reshaped)
            # Flatten: (batch_size * num_parts, 128 * 4 * 4)
            conv_out = conv_out.view(batch_size * num_parts, -1)
            # Apply fc
            out = self.fc(conv_out)
        
        elif self.mode == 'mlp':
            # Flatten ECT
            ect_flat = ect_reshaped.view(batch_size * num_parts, -1)
            # Apply fc
            out = self.fc(ect_flat)
        
        # Reshape back to (batch_size, num_parts, embed_dim)
        out = out.view(batch_size, num_parts, self.embed_dim)
        
        return out


# ============================================================================
# PERMUTATION-EQUIVARIANT LAYERS WITH MASKING (MODIFIED)
# ============================================================================

# ===== ORIGINAL (commented out) =====
# class PermEqui1_max(nn.Module):
#   def __init__(self, in_dim, out_dim):
#     super(PermEqui1_max, self).__init__()
#     self.Gamma = nn.Linear(in_dim, out_dim)
# 
#   def forward(self, x):
#     xm, _ = x.max(1, keepdim=True)
#     x = self.Gamma(x-xm)
#     return x

# ===== NEW (with masking) =====
class PermEqui1_max(nn.Module):
    """
    Permutation-equivariant layer with max pooling and masking support.
    
    Changes:
    - Added mask parameter to handle variable number of parts
    - Masked parts set to -inf before max operation
    """
    def __init__(self, in_dim, out_dim):
        super(PermEqui1_max, self).__init__()
        self.Gamma = nn.Linear(in_dim, out_dim)

    def forward(self, x, mask=None):
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (batch_size, num_parts, in_dim)
        mask : torch.Tensor or None
            Shape (batch_size, num_parts), True for real parts, False for padding
        
        Returns
        -------
        torch.Tensor
            Shape (batch_size, num_parts, out_dim)
        """
        if mask is not None:
            # Create a copy for masking
            x_masked = x.clone()
            # Set padded parts to -inf so they don't affect max
            x_masked[~mask] = -1e9  # Use large negative instead of -inf to avoid NaN
            xm, _ = x_masked.max(1, keepdim=True)
        else:
            xm, _ = x.max(1, keepdim=True)
        
        x = self.Gamma(x - xm)
        return x


# ===== ORIGINAL (commented out) =====
# class PermEqui1_mean(nn.Module):
#   def __init__(self, in_dim, out_dim):
#     super(PermEqui1_mean, self).__init__()
#     self.Gamma = nn.Linear(in_dim, out_dim)
# 
#   def forward(self, x):
#     xm = x.mean(1, keepdim=True)
#     x = self.Gamma(x-xm)
#     return x

# ===== NEW (with masking) =====
class PermEqui1_mean(nn.Module):
    """
    Permutation-equivariant layer with mean pooling and masking support.
    
    Changes:
    - Added mask parameter to handle variable number of parts
    - Masked mean computed only over real parts
    """
    def __init__(self, in_dim, out_dim):
        super(PermEqui1_mean, self).__init__()
        self.Gamma = nn.Linear(in_dim, out_dim)

    def forward(self, x, mask=None):
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (batch_size, num_parts, in_dim)
        mask : torch.Tensor or None
            Shape (batch_size, num_parts), True for real parts, False for padding
        
        Returns
        -------
        torch.Tensor
            Shape (batch_size, num_parts, out_dim)
        """
        if mask is not None:
            # Compute masked mean
            mask_expanded = mask.unsqueeze(-1).float()  # (batch_size, num_parts, 1)
            sum_x = (x * mask_expanded).sum(1, keepdim=True)  # Sum only real parts
            count = mask_expanded.sum(1, keepdim=True)  # Count real parts
            xm = sum_x / (count + 1e-8)  # Avoid division by zero
        else:
            xm = x.mean(1, keepdim=True)
        
        x = self.Gamma(x - xm)
        return x


# ===== ORIGINAL (commented out) =====
# class PermEqui2_max(nn.Module):
#   def __init__(self, in_dim, out_dim):
#     super(PermEqui2_max, self).__init__()
#     self.Gamma = nn.Linear(in_dim, out_dim)
#     self.Lambda = nn.Linear(in_dim, out_dim, bias=False)
# 
#   def forward(self, x):
#     xm, _ = x.max(1, keepdim=True)
#     xm = self.Lambda(xm) 
#     x = self.Gamma(x)
#     x = x - xm
#     return x

# ===== NEW (with masking) =====
class PermEqui2_max(nn.Module):
    """
    Permutation-equivariant layer (Type 2) with max pooling and masking.
    
    Changes:
    - Added mask parameter
    """
    def __init__(self, in_dim, out_dim):
        super(PermEqui2_max, self).__init__()
        self.Gamma = nn.Linear(in_dim, out_dim)
        self.Lambda = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x, mask=None):
        if mask is not None:
            x_masked = x.clone()
            x_masked[~mask] = -1e9
            xm, _ = x_masked.max(1, keepdim=True)
        else:
            xm, _ = x.max(1, keepdim=True)
        
        xm = self.Lambda(xm)
        x = self.Gamma(x)
        x = x - xm
        return x


# ===== ORIGINAL (commented out) =====
# class PermEqui2_mean(nn.Module):
#   def __init__(self, in_dim, out_dim):
#     super(PermEqui2_mean, self).__init__()
#     self.Gamma = nn.Linear(in_dim, out_dim)
#     self.Lambda = nn.Linear(in_dim, out_dim, bias=False)
# 
#   def forward(self, x):
#     xm = x.mean(1, keepdim=True)
#     xm = self.Lambda(xm) 
#     x = self.Gamma(x)
#     x = x - xm
#     return x

# ===== NEW (with masking) =====
class PermEqui2_mean(nn.Module):
    """
    Permutation-equivariant layer (Type 2) with mean pooling and masking.
    
    Changes:
    - Added mask parameter
    """
    def __init__(self, in_dim, out_dim):
        super(PermEqui2_mean, self).__init__()
        self.Gamma = nn.Linear(in_dim, out_dim)
        self.Lambda = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x, mask=None):
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).float()
            sum_x = (x * mask_expanded).sum(1, keepdim=True)
            count = mask_expanded.sum(1, keepdim=True)
            xm = sum_x / (count + 1e-8)
        else:
            xm = x.mean(1, keepdim=True)
        
        xm = self.Lambda(xm)
        x = self.Gamma(x)
        x = x - xm
        return x


# ============================================================================
# MAIN MODEL CLASSES (MODIFIED)
# ============================================================================

# ===== ORIGINAL (commented out) =====
# class DTanh(nn.Module):
#   def __init__(self, d_dim, x_dim=3, pool = 'mean'):
#     super(DTanh, self).__init__()
#     self.d_dim = d_dim
#     self.x_dim = x_dim
#
#     if pool == 'max1':
#         self.phi = nn.Sequential(
#           PermEqui1_max(self.x_dim, self.d_dim),
#           nn.Tanh(),
#           PermEqui1_max(self.d_dim, self.d_dim),
#           nn.Tanh(),
#           PermEqui1_max(self.d_dim, self.d_dim),
#           nn.Tanh(),
#         )
#     # ... other pool types ...
#
#     self.ro = nn.Sequential(
#        nn.Dropout(p=0.5),
#        nn.Linear(self.d_dim, self.d_dim),
#        nn.Tanh(),
#        nn.Dropout(p=0.5),
#        nn.Linear(self.d_dim, 40),  # 40 classes for classification
#     )
#
#   def forward(self, x):
#     phi_output = self.phi(x)
#     sum_output, _ = phi_output.max(1)
#     ro_output = self.ro(sum_output)
#     return ro_output

# ===== NEW (compositional ECT reconstruction) =====
class CompositionalECTModel(nn.Module):
    """
    Compositional ECT reconstruction model using DeepSets architecture.
    
    Changes from original DTanh:
    1. Input: (part_ects, part_features, masks) instead of point coords
    2. Added ECT encoder module
    3. Input dimension = ect_embed_dim + structural_feature_dim
    4. Output: reconstructed ECT (num_thetas, resolution) instead of class logits
    5. All layers support masking for variable parts
    """
    
    def __init__(
        self,
        d_dim=256,
        num_thetas=64,
        ect_resolution=64,
        ect_embed_dim=128,
        structural_feature_dim=10,
        pool='max1',
        ect_encoder_mode='cnn',
        output_activation='sigmoid' 
    ):
        super(CompositionalECTModel, self).__init__()
        self.d_dim = d_dim
        self.num_thetas = num_thetas
        self.ect_resolution = ect_resolution
        self.ect_embed_dim = ect_embed_dim
        self.structural_feature_dim = structural_feature_dim
        
        # NEW: ECT encoder to process 2D ECT images
        self.ect_encoder = ECTEncoder(
            num_thetas=num_thetas,
            resolution=ect_resolution,
            embed_dim=ect_embed_dim,
            mode=ect_encoder_mode
        )
        
        # CHANGED: Input dimension is now ECT embedding + structural features
        # Original: x_dim = 3 (xyz coordinates)
        # New: x_dim = ect_embed_dim + structural_feature_dim
        x_dim = ect_embed_dim + structural_feature_dim
        self.input_norm = nn.LayerNorm(x_dim)
        
        # MODIFIED: PermEqui layers now support masking
        if pool == 'max':
            self.phi = nn.ModuleList([
                PermEqui2_max(x_dim, self.d_dim),
                PermEqui2_max(self.d_dim, self.d_dim),
                PermEqui2_max(self.d_dim, self.d_dim),
            ])
        elif pool == 'max1':
            self.phi = nn.ModuleList([
                PermEqui1_max(x_dim, self.d_dim),
                PermEqui1_max(self.d_dim, self.d_dim),
                PermEqui1_max(self.d_dim, self.d_dim),
            ])
        elif pool == 'mean':
            self.phi = nn.ModuleList([
                PermEqui2_mean(x_dim, self.d_dim),
                PermEqui2_mean(self.d_dim, self.d_dim),
                PermEqui2_mean(self.d_dim, self.d_dim),
            ])
        elif pool == 'mean1':
            self.phi = nn.ModuleList([
                PermEqui1_mean(x_dim, self.d_dim),
                PermEqui1_mean(self.d_dim, self.d_dim),
                PermEqui1_mean(self.d_dim, self.d_dim),
            ])
        
        self.activations = nn.ModuleList([
            nn.Tanh(),
            nn.Tanh(),
            nn.Tanh()
        ])
        
        # CHANGED: Output head is now ECT decoder instead of classifier
        # Original: outputs 40 class logits
        # New: outputs reconstructed ECT (num_thetas * resolution)
        self.decoder = nn.Sequential(
            nn.Dropout(p=0.5), # 0.5
            nn.Linear(self.d_dim, self.d_dim),
            nn.Tanh(),
            nn.Dropout(p=0.5), # 0.5
            nn.Linear(self.d_dim, self.d_dim),
            nn.Tanh(),
            nn.Linear(self.d_dim, num_thetas * ect_resolution),
        )
        

        # Output activation to match target range [0, 1]
        if output_activation == 'sigmoid':
            self.output_act = nn.Sigmoid()
        elif output_activation == 'identity':
            self.output_act = nn.Identity()
        else:
            raise ValueError("output_activation must be 'sigmoid' or 'identity'")

        print(self)
    
    def forward(self, part_ects, part_features, masks):
        """
        Forward pass for compositional ECT reconstruction.
        
        Parameters
        ----------
        part_ects : torch.Tensor
            Shape (batch_size, max_parts, num_thetas, resolution)
        part_features : torch.Tensor
            Shape (batch_size, max_parts, structural_feature_dim)
        masks : torch.Tensor
            Shape (batch_size, max_parts), True for real parts
        
        Returns
        -------
        torch.Tensor
            Reconstructed ECT, shape (batch_size, num_thetas, resolution)
        """
        # NEW: Encode ECT images to feature vectors
        # Input: (batch_size, max_parts, num_thetas, resolution)
        # Output: (batch_size, max_parts, ect_embed_dim)
        ect_embeddings = self.ect_encoder(part_ects)
        
        # NEW: Concatenate ECT embeddings with structural features
        # (batch_size, max_parts, ect_embed_dim + structural_feature_dim)
        x = torch.cat([ect_embeddings, part_features], dim=-1)
        x = self.input_norm(x)
        
        # MODIFIED: Pass through PermEqui layers with masking
        # Original: phi_output = self.phi(x)
        # New: Sequential with masking
        for layer, activation in zip(self.phi, self.activations):
            x = layer(x, mask=masks)
            x = activation(x)
        
        # MODIFIED: Pooling with masking
        # Original: sum_output, _ = phi_output.max(1)
        # New: Masked max pooling
        if masks is not None:
            x_masked = x.clone()
            x_masked[~masks] = -1e9
            pooled, _ = x_masked.max(1)
        else:
            pooled, _ = x.max(1)
        
        # CHANGED: Decode to ECT instead of classify
        # Original: ro_output = self.ro(sum_output)  # (batch_size, 40)
        # New: decoder output
        decoded = self.decoder(pooled)  # (batch_size, num_thetas * resolution)
        
        # Reshape to ECT format
        reconstructed_ect = decoded.view(-1, self.num_thetas, self.ect_resolution)
        reconstructed_ect = self.output_act(reconstructed_ect)
        
        return reconstructed_ect


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def clip_grad(model, max_norm):
    """Gradient clipping utility (unchanged)."""
    total_norm = 0
    for p in model.parameters():
        param_norm = p.grad.data.norm(2)
        total_norm += param_norm ** 2
    total_norm = total_norm ** (0.5)
    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1:
        for p in model.parameters():
            p.grad.data.mul_(clip_coef)
    return total_norm
