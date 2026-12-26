# %%
'''
Donor-Free, Training-Free Face Anonymization Framework

METHODOLOGY:
============
A donor-free, training-free face anonymization framework using a pre-trained Latent Diffusion 
Model with THREE-WAY Laplacian pyramid fusion. The method uses an offline library of synthetic 
demographic prototypes (generated from text prompts) and applies weighted Laplacian pyramid 
fusion during reverse diffusion to balance privacy, demographic preservation, and utility.

Pipeline Overview:
==================

OFFLINE PHASE (Run once):
--------------------------
1. For each demographic class:
   a. Generate K synthetic faces using text prompts (e.g., "asian, female, young")
   b. Average the K faces to create one prototype per class
   c. Compute and store the Laplacian pyramid of each prototype
   
   Result: Prototype library with pre-computed pyramids for all classes

ONLINE PHASE (Per target image):
---------------------------------
1. ENCODE: Original target face → VAE latent representation z ∈ ℝ^{4×H×W}
   
2. COMPUTE TARGET PYRAMID: Build Laplacian pyramid L_tar of original target image (once)
   
3. SELECT SYNTHETIC PROTOTYPE: Load pre-computed pyramid L_syn for target's demographic class
   
4. REVERSE DIFFUSION WITH THREE-WAY FUSION: For each timestep t from T-1 to 0:
   a. Run UNet prediction + scheduler step → get latent x_t
   b. Decode x_t → current prediction image
   c. Build Laplacian pyramid L_gen of current prediction
   d. **THREE-WAY FUSION** at every pyramid level ℓ:
      
      L_ℓ^fused = w_ℓ^tar * L_ℓ^tar + w_ℓ^syn * L_ℓ^syn + w_ℓ^gen * L_ℓ^gen
      
      where: w_ℓ^tar + w_ℓ^syn + w_ℓ^gen = 1.0
      
      • L_tar: Original target (preserves utility)
      • L_syn: Synthetic prototype (demographic guidance)
      • L_gen: Diffusion prediction (anonymization)
      
   e. Reconstruct fused image from pyramid
   f. Re-encode fused image → updated latent for next step
   
5. FINAL OUTPUT: After t=0, the fused image is the anonymized face

Key Features:
=============
✓ Donor-Free: Uses only synthetic prototypes from text prompts, no real donor images
✓ Training-Free: Leverages pre-trained LDM without any fine-tuning
✓ Three-Way Fusion: Balances target, synthetic, and prediction pyramids
✓ Privacy Presets: Three built-in configurations for different privacy levels

PRIVACY PRESETS:
================
The framework offers three privacy-utility trade-off configurations:

Preset A - Mild Privacy (High Utility):
----------------------------------------
• Target weight:      w_tar = 0.5  (high original feature preservation)
• Synthetic weight:   w_syn = 0.3  (moderate demographic guidance)
• Prediction weight:  w_gen = 0.2  (minimal anonymization)
• Use case: Scenarios requiring high utility with minimal anonymization

Preset B - Medium Privacy (Balanced):
--------------------------------------
• Target weight:      w_tar = 0.3  (balanced original preservation)
• Synthetic weight:   w_syn = 0.4  (strong demographic guidance)
• Prediction weight:  w_gen = 0.3  (moderate anonymization)
• Use case: Standard anonymization with good privacy-utility balance (DEFAULT)

Preset C - Strong Privacy (High Anonymization):
------------------------------------------------
• Target weight:      w_tar = 0.1  (minimal original features)
• Synthetic weight:   w_syn = 0.5  (dominant demographic structure)
• Prediction weight:  w_gen = 0.4  (strong identity replacement)
• Use case: Maximum privacy scenarios where utility can be reduced

LEVEL-DEPENDENT WEIGHTS (Advanced):
====================================
Enable frequency-adaptive fusion with different weights for high vs low frequency bands:

• High-Frequency Bands (fine details, identity markers):
  - Focus on anonymization by using high prediction weight
  - Default: w_tar=0.1, w_syn=0.2, w_gen=0.7
  
• Low-Frequency Bands (coarse structure, demographics):
  - Focus on demographic preservation by using high synthetic weight
  - Default: w_tar=0.2, w_syn=0.6, w_gen=0.2

This provides superior privacy-demographic balance by treating different frequency
components appropriately: anonymize fine identity details while preserving coarse
demographic structure.

Usage:
======
# Step 1: Generate prototypes (offline, run once per dataset):
python TestingWithoriginal_Dp_style.py --generate_prototypes --k_prototypes 5

# Step 2: Anonymize faces using privacy presets:
python TestingWithoriginal_Dp_style.py --privacy_preset A  # Mild privacy
python TestingWithoriginal_Dp_style.py --privacy_preset B  # Medium privacy (default)
python TestingWithoriginal_Dp_style.py --privacy_preset C  # Strong privacy

# Or use custom uniform weights:
python TestingWithoriginal_Dp_style.py --w_target 0.4 --w_synthetic 0.35 --w_prediction 0.25

# Or use level-dependent weights (RECOMMENDED for best privacy-demographic balance):
python TestingWithoriginal_Dp_style.py --use_level_weights \
    --high_freq_target 0.1 --high_freq_synthetic 0.2 --high_freq_prediction 0.7 \
    --low_freq_target 0.2 --low_freq_synthetic 0.6 --low_freq_prediction 0.2

# Advanced options:
python TestingWithoriginal_Dp_style.py --privacy_preset B --pyramid_levels 4 --k_prototypes 10
'''
import os
import random
import math
import time
from glob import glob
from typing import Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torchvision import datasets
import torchvision.transforms.functional as TF
from IPython.display import clear_output
from PIL import ImageColor, Image, ImageDraw
import torch
import torchvision
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
import torchvision.transforms as transforms

from transformers import CLIPTokenizer, CLIPTextModel
from transformers import CLIPProcessor, CLIPModel

import lpips
from tqdm import tqdm
from torchvision.utils import make_grid
from unet_cond_Matriyoshka import Unet
from vae import VAE
from linear_noise_scheduler import LinearNoiseScheduler
import argparse
import csv
import json

parser = argparse.ArgumentParser()
parser.add_argument('-t', '--text_weight', type=float, default=1.0, help='Weight for text conditioning (0.0-1.0)')
parser.add_argument('-i', '--image_weight', type=float, default=None, 
                    help='Weight for image conditioning (0.0-1.0). If not set, computed as 1.0 - text_weight. '
                         'For --no_target_fusion, recommended: 0.3-0.5 (target guidance via CLIP embeddings)')
parser.add_argument('--scs_masking', type=str, default='no_scs', help='no_scs: LapDiff without SCS masking, otherwise specify masking strategy, such as strong uses 128, moderate uses 256, or mild uses 512')                         
parser.add_argument('--scs_mode', type=str, default='full', help='full: SCS without masking, otherwise specify placing strategy of mask, such as prefix, middle, suffix, or random')
parser.add_argument('--k_prototypes', type=int, default=25,
                    help='Maximum prototype cap per class. Actual K is determined adaptively by class size: '
                         '<15 images→5, 15-30→10, 30-60→15, 60-100→20, >100→25 prototypes')
parser.add_argument('--pyramid_levels', type=int, default=3, help='Number of Laplacian pyramid levels for frequency fusion')
parser.add_argument('--fusion_frequency', type=int, default=10, help='Apply pyramid fusion every N steps (1=every step, 10=every 10 steps). Higher=faster but less fusion.')
parser.add_argument('--prototype_steps', type=int, default=500, help='Number of diffusion steps for prototype generation (lower = faster, less quality)')

# Privacy preset options
parser.add_argument('--privacy_preset', type=str, default=None, 
                    choices=['A', 'B', 'C', 'D', 'E', 'mild', 'medium', 'strong', 'maximum', 'zero'],
                    help='Privacy: A/mild, B/medium, C/strong, D/maximum, E/zero (no target leakage)')

# Manual weight configuration (overrides preset if specified)
parser.add_argument('--w_target', type=float, default=None, help='Weight for target pyramid at each level (overrides preset)')
parser.add_argument('--w_synthetic', type=float, default=None, help='Weight for synthetic pyramid at each level (overrides preset)')
parser.add_argument('--w_prediction', type=float, default=None, help='Weight for prediction pyramid at each level (overrides preset)')

# Level-dependent weights (frequency-adaptive fusion)
parser.add_argument('--use_level_weights', action='store_true', 
                    help='Use different weights for high-frequency (identity) vs low-frequency (demographic) bands')
parser.add_argument('--high_freq_target', type=float, default=0.0, help='Target weight for high-frequency levels (0.0 = no identity leakage)')
parser.add_argument('--high_freq_synthetic', type=float, default=0.25, help='Synthetic weight for high-frequency levels (balanced with stop_synthetic_at_step)')
parser.add_argument('--high_freq_prediction', type=float, default=0.75, help='Prediction weight for high-frequency levels (dominant but reasonable)')
parser.add_argument('--low_freq_target', type=float, default=0.05, help='Target weight for low-frequency levels (minimal pose hint, max privacy)')
parser.add_argument('--low_freq_synthetic', type=float, default=0.45, help='Synthetic weight for low-frequency levels (demographic preservation)')
parser.add_argument('--low_freq_prediction', type=float, default=0.50, help='Prediction weight for low-frequency levels (balanced quality)')

parser.add_argument('--experiment_seed', type=int, default=42, help='Seed for reproducible prototype selection')
parser.add_argument('--direct_sr_fusion', action='store_true',
                    help='Direct real-target + synthetic prototype Laplacian fusion, WITHOUT online reverse diffusion')
parser.add_argument('--inspect_trajectory', action='store_true',
                    help='Diagnostic mode: save all scheduler and post-fusion frames for first image with CSV; stop after first batch')

parser.add_argument('--generate_prototypes', action='store_true', help='Generate and save synthetic prototypes (offline phase)')
parser.add_argument('--prototype_dir', type=str, default='synthetic_prototypes', help='Directory to save/load prototypes')

# Performance optimization flags
parser.add_argument('--latent_fusion', action='store_true', help='Use latent-space fusion (2-3x speedup by eliminating VAE decode/encode in loop)')
parser.add_argument('--rotate_prototypes', action='store_true', help='Rotate through K distinct prototypes instead of using single averaged prototype (reduces bias)')
parser.add_argument('--pose_aware_selection', action='store_true', 
                    help='Intelligently select prototype from K options based on pose similarity to target. '
                         'Improves utility (+5-7%% expected) without compromising privacy. '
                         'Requires --rotate_prototypes to be enabled.')
parser.add_argument('--use_geometric_pose', action='store_true',
                    help='Use geometric pose matching (yaw/pitch/roll) instead of CLIP embeddings. '
                         'Provides better prototype distribution and avoids CLIP bias toward frontal faces. '
                         'Recommended when prototypes have diverse poses but CLIP keeps selecting same 1-2.')
parser.add_argument('--dynamic_prototype_rotation', action='store_true',
                    help='Rotate through different prototypes during denoising (every 50 steps by default). '
                         'Reduces synthetic dominance by using multiple prototypes instead of one. '
                         'Recommended to prevent outputs from looking too similar to one synthetic face.')
parser.add_argument('--rotation_interval', type=int, default=50,
                    help='Number of denoising steps before switching to next prototype. '
                         'Shorter interval = more diversity, less synthetic dominance. '
                         'Recommended: K=5→100 steps, K=10→50 steps, K=15→33 steps, K=20-25→25 steps. Only used with --dynamic_prototype_rotation.')
parser.add_argument('--adaptive_synthetic_decay', action='store_true',
                    help='Gradually reduce synthetic weight during denoising (strong early for anonymization, weak late for quality). '
                         'Prevents synthetic face from dominating final output while maintaining privacy.')
parser.add_argument('--exponential_decay', action='store_true',
                    help='Use exponential decay instead of linear (much more aggressive). '
                         'With exponential: synthetic drops rapidly in first 100 steps, becomes negligible by step 200.')
parser.add_argument('--min_synthetic_ratio', type=float, default=0.1,
                    help='Minimum synthetic weight at final steps as ratio of original (0.1 = 10%%, EXTREME DECAY). '
                         'At step 0, synthetic weight decays to this minimum. Lower = less synthetic dominance. Only used with --adaptive_synthetic_decay.')
parser.add_argument('--stop_synthetic_at_step', type=int, default=None,
                    help='Completely stop using synthetic fusion after this step (e.g., 200). '
                         'Steps below this value use PURE diffusion (prediction only, no synthetic). '
                         'Recommended: 200 (demographics set early, quality refined late). Use None to always fuse.')

# Fusion strategy flags
parser.add_argument('--no_target_fusion', action='store_true', 
                    help='Remove target pyramid from fusion (2-way: synthetic + prediction only). '
                         'Target guidance comes purely from model conditioning (text + image embeddings). '
                         'Benefits: (1) Better privacy (no target leakage in fusion), '
                         '(2) Faster (no target pyramid computation), '
                         '(3) Simpler fusion (only synthetic + prediction)')

args = parser.parse_args()

if args.inspect_trajectory and args.direct_sr_fusion:
    parser.error("--inspect_trajectory requires online diffusion; remove --direct_sr_fusion")

if args.direct_sr_fusion:
    random.seed(args.experiment_seed)
    np.random.seed(args.experiment_seed)
    torch.manual_seed(args.experiment_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.experiment_seed)

if args.direct_sr_fusion:
    if args.no_target_fusion:
        raise ValueError("Direct S/R fusion requires the target pyramid. REMOVE --no_target_fusion.")
    if not args.use_level_weights:
        raise ValueError("Direct S/R frequency ablation requires --use_level_weights.")
    if abs(args.high_freq_prediction) > 1e-9 or abs(args.low_freq_prediction) > 1e-9:
        raise ValueError("Direct S/R fusion requires both prediction weights to be 0.")
    if args.generate_prototypes:
        raise ValueError("Use an existing prototype library; remove --generate_prototypes for a diffusion-free run.")
    print("DIRECT S/R FUSION: No online UNet inference or diffusion scheduler will be executed.")

# ============================================================================
# ARGUMENT VALIDATION
# ============================================================================
if args.pose_aware_selection and not args.rotate_prototypes:
    raise ValueError("--pose_aware_selection requires --rotate_prototypes to be enabled. "
                     "Pose-aware selection chooses from K prototypes, which requires K-rotation mode.")

# ============================================================================
# PRIVACY PRESETS - Three-way pyramid fusion weights
# ============================================================================
# At each level ℓ: L_ℓ^fused = w_ℓ^tar * L_ℓ^tar + w_ℓ^syn * L_ℓ^syn + w_ℓ^gen * L_ℓ^gen
# Constraint: w_ℓ^tar + w_ℓ^syn + w_ℓ^gen = 1.0
# 
# UNIFORM WEIGHTS (default):
# - Same weights applied to all pyramid levels
#
# LEVEL-DEPENDENT WEIGHTS (--use_level_weights):
# - High-frequency levels (fine details): Focus on anonymization
# - Low-frequency levels (coarse structure): Focus on demographic preservation
#
# Preset A - Mild Privacy:
#   - High target preservation (keeps more original features)
#   - Moderate synthetic demographic guidance
#   - Low prediction weight
#   - Use case: Minimal anonymization, high utility
#
# Preset B - Medium Privacy:
#   - Balanced between target, synthetic, and prediction
#   - Good privacy-utility trade-off
#   - Use case: Standard anonymization scenarios
#
# Preset C - Strong Privacy:
#   - Low target preservation (removes original features)
#   - High synthetic demographic dominance
#   - High prediction weight for identity replacement
#   - Use case: Maximum anonymization, lower utility acceptable
# ============================================================================

PRIVACY_PRESETS = {
    'A': {'w_target': 0.5, 'w_synthetic': 0.3, 'w_prediction': 0.2, 'description': 'Mild Privacy'},
    'B': {'w_target': 0.3, 'w_synthetic': 0.4, 'w_prediction': 0.3, 'description': 'Medium Privacy'},
    'C': {'w_target': 0.1, 'w_synthetic': 0.5, 'w_prediction': 0.4, 'description': 'Strong Privacy'},
    # 'C': {'w_target': 0.0, 'w_synthetic': 0.6, 'w_prediction': 0.4, 'description': 'Strong Privacy'},
    'D': {'w_target': 0.05, 'w_synthetic': 0.55, 'w_prediction': 0.40, 'description': 'Maximum Privacy'},
    'E': {'w_target': 0.0, 'w_synthetic': 0.60, 'w_prediction': 0.40, 'description': 'Zero Target (No Identity Leakage)'},
    'mild': {'w_target': 0.5, 'w_synthetic': 0.3, 'w_prediction': 0.2, 'description': 'Mild Privacy'},
    'medium': {'w_target': 0.3, 'w_synthetic': 0.4, 'w_prediction': 0.3, 'description': 'Medium Privacy'},
    'strong': {'w_target': 0.1, 'w_synthetic': 0.5, 'w_prediction': 0.4, 'description': 'Strong Privacy'},
    'maximum': {'w_target': 0.05, 'w_synthetic': 0.55, 'w_prediction': 0.40, 'description': 'Maximum Privacy'},
    'zero': {'w_target': 0.0, 'w_synthetic': 0.60, 'w_prediction': 0.40, 'description': 'Zero Target (No Identity Leakage)'},
}

# Validate level-dependent weights if enabled
if args.use_level_weights:
    if args.no_target_fusion:
        # 2-way fusion: only synthetic + prediction (target weight forced to 0)
        args.high_freq_target = 0.0
        args.low_freq_target = 0.0
        
        # Renormalize synthetic + prediction weights to sum to 1.0
        high_freq_sum = args.high_freq_synthetic + args.high_freq_prediction
        if abs(high_freq_sum - 1.0) > 1e-6:
            print(f"INFO: Renormalizing high-frequency weights (no target fusion)")
            args.high_freq_synthetic /= high_freq_sum
            args.high_freq_prediction /= high_freq_sum
        
        low_freq_sum = args.low_freq_synthetic + args.low_freq_prediction
        if abs(low_freq_sum - 1.0) > 1e-6:
            print(f"INFO: Renormalizing low-frequency weights (no target fusion)")
            args.low_freq_synthetic /= low_freq_sum
            args.low_freq_prediction /= low_freq_sum
    else:
        # 3-way fusion: validate all three weights sum to 1.0
        high_freq_sum = args.high_freq_target + args.high_freq_synthetic + args.high_freq_prediction
        if abs(high_freq_sum - 1.0) > 1e-6:
            print(f"WARNING: High-frequency weights sum to {high_freq_sum:.4f}, normalizing to 1.0")
            args.high_freq_target /= high_freq_sum
            args.high_freq_synthetic /= high_freq_sum
            args.high_freq_prediction /= high_freq_sum
        
        low_freq_sum = args.low_freq_target + args.low_freq_synthetic + args.low_freq_prediction
        if abs(low_freq_sum - 1.0) > 1e-6:
            print(f"WARNING: Low-frequency weights sum to {low_freq_sum:.4f}, normalizing to 1.0")
            args.low_freq_target /= low_freq_sum
            args.low_freq_synthetic /= low_freq_sum
            args.low_freq_prediction /= low_freq_sum
    
    print(f"\n{'='*80}")
    if args.no_target_fusion:
        print("2-WAY FUSION (NO TARGET - Maximum Privacy)")
    else:
        print("3-WAY FUSION (LEVEL-DEPENDENT WEIGHTS)")
    print(f"{'='*80}")
    print("High-frequency bands (identity details - anonymization focus):")
    print(f"  - Target weight:      {args.high_freq_target:.2f}")
    print(f"  - Synthetic weight:   {args.high_freq_synthetic:.2f}")
    print(f"  - Prediction weight:  {args.high_freq_prediction:.2f}")
    print(f"  - Sum: {args.high_freq_target + args.high_freq_synthetic + args.high_freq_prediction:.2f}")
    print(f"\nLow-frequency bands (demographic structure - preservation focus):")
    print(f"  - Target weight:      {args.low_freq_target:.2f}")
    print(f"  - Synthetic weight:   {args.low_freq_synthetic:.2f}")
    print(f"  - Prediction weight:  {args.low_freq_prediction:.2f}")
    print(f"  - Sum: {args.low_freq_target + args.low_freq_synthetic + args.low_freq_prediction:.2f}")
    print(f"{'='*80}\n")

# Apply preset or use manual weights
if args.privacy_preset:
    preset = PRIVACY_PRESETS[args.privacy_preset]
    args.w_target = preset['w_target']
    args.w_synthetic = preset['w_synthetic']
    args.w_prediction = preset['w_prediction']
    
    # Override target weight if using no_target_fusion
    if args.no_target_fusion:
        args.w_target = 0.0
        # Use uniform equal weights for synthetic and prediction
        args.w_synthetic = 0.5
        args.w_prediction = 0.5
    
    print(f"\n{'='*80}")
    if args.no_target_fusion:
        print(f"PRIVACY PRESET: {preset['description']} (2-WAY FUSION - NO TARGET)")
    else:
        print(f"PRIVACY PRESET: {preset['description']} (Preset {args.privacy_preset.upper()})")
    print(f"{'='*80}")
    print(f"Target weight (w_tar):      {args.w_target:.2f}")
    print(f"Synthetic weight (w_syn):   {args.w_synthetic:.2f}")
    print(f"Prediction weight (w_gen):  {args.w_prediction:.2f}")
    print(f"Sum: {args.w_target + args.w_synthetic + args.w_prediction:.2f}")
    print(f"{'='*80}\n")
else:
    # Default to Medium Privacy (Preset B) if no preset or manual weights specified
    if args.w_target is None or args.w_synthetic is None or args.w_prediction is None:
        print(f"\n{'='*80}")
        print("No privacy preset specified. Using default: Medium Privacy (Preset B)")
        print(f"{'='*80}")
        args.w_target = 0.3
        args.w_synthetic = 0.4
        args.w_prediction = 0.3
    
    # Override target weight if using no_target_fusion
    if args.no_target_fusion:
        args.w_target = 0.0
        # Use uniform equal weights for synthetic and prediction
        args.w_synthetic = 0.5
        args.w_prediction = 0.5
    
    # Validate manual weights sum to 1.0
    weight_sum = args.w_target + args.w_synthetic + args.w_prediction
    if abs(weight_sum - 1.0) > 1e-6:
        print(f"WARNING: Weights sum to {weight_sum:.4f}, normalizing to 1.0")
        args.w_target /= weight_sum
        args.w_synthetic /= weight_sum
        args.w_prediction /= weight_sum
    
    print(f"Target weight (w_tar):      {args.w_target:.2f}")
    print(f"Synthetic weight (w_syn):   {args.w_synthetic:.2f}")
    print(f"Prediction weight (w_gen):  {args.w_prediction:.2f}")
    print(f"{'='*80}\n")

# %%
import os
# Suppress OpenVINO warnings
os.environ['OPENVINO_LOG_LEVEL'] = 'ERROR'
os.environ['INTEL_EXTENSION_FOR_PYTORCH_CPU_FALLBACK'] = '1'

if torch.cuda.is_available():
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    print("CUDA is available. Using GPU.")
elif torch.xpu.is_available():
    import intel_extension_for_pytorch as ipex
    # Configure Intel XPU settings
    os.environ['IPEX_XPU_ONEDNN_LAYOUT'] = '1'
    os.environ['IPEX_MERGE_MATERIALIZE'] = '1'
    device = torch.device("xpu")
    print("XPU is available. Using XPU.")
else:
    device = torch.device("cpu")
    print("CUDA and XPU are not available. Using CPU.")

# %%

def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed_block_start():
    _sync()
    return time.perf_counter()


def timed_block_end(start_time):
    _sync()
    return time.perf_counter() - start_time


def build_laplacian_pyramid(image, levels=3):
    """
    Build a Laplacian pyramid for multi-scale frequency decomposition.
    
    Args:
        image (torch.Tensor): Input image tensor [B, C, H, W]
        levels (int): Number of pyramid levels
    
    Returns:
        list: Laplacian pyramid with levels from fine to coarse
    """
    pyramid = []
    current = image
    
    for i in range(levels - 1):
        # Downsample
        downsampled = F.avg_pool2d(current, kernel_size=2, stride=2)
        # Upsample back to original size
        upsampled = F.interpolate(downsampled, size=current.shape[-2:], mode='bilinear', align_corners=False)
        # Laplacian = current - upsampled (high-frequency details)
        laplacian = current - upsampled
        pyramid.append(laplacian)
        current = downsampled
    
    # Add the final low-frequency residual
    pyramid.append(current)
    
    return pyramid


def build_laplacian_pyramid_latent(latent, levels=3):
    """
    Build a Laplacian pyramid directly in latent space (4xHxW) for efficiency.
    This avoids VAE decode/encode cycles during fusion.
    
    Args:
        latent (torch.Tensor): Input latent tensor [B, 4, H, W]
        levels (int): Number of pyramid levels
    
    Returns:
        list: Laplacian pyramid with levels from fine to coarse
    """
    pyramid = []
    current = latent
    
    for i in range(levels - 1):
        # Downsample in latent space
        downsampled = F.avg_pool2d(current, kernel_size=2, stride=2)
        # Upsample back to original latent size
        upsampled = F.interpolate(downsampled, size=current.shape[-2:], mode='bilinear', align_corners=False)
        # Laplacian = current - upsampled (high-frequency details in latent space)
        laplacian = current - upsampled
        pyramid.append(laplacian)
        current = downsampled
    
    # Add the final low-frequency residual
    pyramid.append(current)
    
    return pyramid



def reconstruct_from_pyramid(pyramid):
    """
    Reconstruct image from Laplacian pyramid.
    
    Args:
        pyramid (list): Laplacian pyramid from fine to coarse
    
    Returns:
        torch.Tensor: Reconstructed image
    """
    # Start with the coarsest level
    current = pyramid[-1]
    
    # Progressively add finer details
    for i in range(len(pyramid) - 2, -1, -1):
        # Upsample current level
        upsampled = F.interpolate(current, size=pyramid[i].shape[-2:], mode='bilinear', align_corners=False)
        # Add high-frequency details
        current = upsampled + pyramid[i]
    
    return current


def visualize_pyramid_levels(pyramid, save_path, title="Pyramid"):
    """
    Create a visualization showing all pyramid levels side-by-side.
    
    Args:
        pyramid (list): Laplacian pyramid (one image, not batch)
        save_path (str): Path to save the visualization
        title (str): Title for the visualization
    """
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    
    num_levels = len(pyramid)
    fig, axes = plt.subplots(1, num_levels, figsize=(num_levels * 4, 4))
    
    if num_levels == 1:
        axes = [axes]
    
    for level_idx, level_tensor in enumerate(pyramid):
        # Convert to numpy for visualization
        level_np = level_tensor.cpu().numpy()
        
        # Handle different channel configurations
        if level_np.shape[0] == 3:  # RGB
            level_np = np.transpose(level_np, (1, 2, 0))
        elif level_np.shape[0] == 1:  # Grayscale
            level_np = level_np[0]
        
        # Normalize for visualization
        level_np = (level_np - level_np.min()) / (level_np.max() - level_np.min() + 1e-8)
        
        axes[level_idx].imshow(level_np, cmap='gray' if len(level_np.shape) == 2 else None)
        axes[level_idx].set_title(f'Level {level_idx}\n{"High-freq" if level_idx < num_levels-1 else "Low-freq"}')
        axes[level_idx].axis('off')
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def fuse_pyramids(target_pyramid, synthetic_pyramid, prediction_pyramid, 
                  w_target=0.3, w_synthetic=0.4, w_prediction=0.3,
                  use_level_weights=False,
                  high_freq_weights=None, low_freq_weights=None):
    """
    Fuse Laplacian pyramids from target, synthetic prototype, and current prediction.
    
    Implements the three-way weighted fusion formula:
        L_ℓ^fused = w_ℓ^tar * L_ℓ^tar + w_ℓ^syn * L_ℓ^syn + w_ℓ^gen * L_ℓ^gen
        
    Where: w_ℓ^tar + w_ℓ^syn + w_ℓ^gen = 1.0 at every level ℓ
    
    Strategy:
    - Target pyramid (L^tar): Preserves original image features (utility)
    - Synthetic pyramid (L^syn): Provides demographic structure (privacy + demographic preservation)
    - Prediction pyramid (L^gen): Contributes diffusion-generated features (anonymization)
    
    Fusion Modes:
    1. Uniform weights (use_level_weights=False): Same weights for all pyramid levels
    2. Level-dependent weights (use_level_weights=True): 
       - High-frequency levels (0 to n-2): Use high_freq_weights (identity removal)
       - Low-frequency level (n-1): Use low_freq_weights (demographic preservation)
    
    Args:
        target_pyramid (list): Laplacian pyramid of original target image
        synthetic_pyramid (list): Laplacian pyramid of the synthetic prototype for this class
        prediction_pyramid (list): Laplacian pyramid of current diffusion prediction
        w_target (float): Uniform weight for target pyramid (if not using level weights)
        w_synthetic (float): Uniform weight for synthetic pyramid (if not using level weights)
        w_prediction (float): Uniform weight for prediction pyramid (if not using level weights)
        use_level_weights (bool): Whether to use different weights for high/low frequency bands
        high_freq_weights (tuple): (w_tar, w_syn, w_gen) for high-frequency levels
        low_freq_weights (tuple): (w_tar, w_syn, w_gen) for low-frequency level
    
    Returns:
        torch.Tensor: Fused image reconstructed from the weighted pyramid
    """
    fused_pyramid = []
    num_levels = len(prediction_pyramid)
    
    if use_level_weights:
        # Level-dependent fusion: different weights for high/low frequency
        assert high_freq_weights is not None and low_freq_weights is not None, \
            "Must provide high_freq_weights and low_freq_weights when use_level_weights=True"
        
        high_w_tar, high_w_syn, high_w_gen = high_freq_weights
        low_w_tar, low_w_syn, low_w_gen = low_freq_weights
        
        # Validate high-frequency weights
        high_sum = high_w_tar + high_w_syn + high_w_gen
        assert abs(high_sum - 1.0) < 1e-6, f"High-freq weights must sum to 1.0, got {high_sum}"
        
        # Validate low-frequency weights
        low_sum = low_w_tar + low_w_syn + low_w_gen
        assert abs(low_sum - 1.0) < 1e-6, f"Low-freq weights must sum to 1.0, got {low_sum}"
        
        for level in range(num_levels):
            if level < num_levels - 1:
                # High-frequency levels: Focus on identity removal
                # Use prediction heavily to anonymize fine details
                fused_level = (high_w_tar * target_pyramid[level] + 
                              high_w_syn * synthetic_pyramid[level] + 
                              high_w_gen * prediction_pyramid[level])
            else:
                # Low-frequency level (coarsest): Focus on demographic preservation
                # Use synthetic heavily to maintain demographic structure
                fused_level = (low_w_tar * target_pyramid[level] + 
                              low_w_syn * synthetic_pyramid[level] + 
                              low_w_gen * prediction_pyramid[level])
            
            fused_pyramid.append(fused_level)
    else:
        # Uniform fusion: same weights for all levels
        weight_sum = w_target + w_synthetic + w_prediction
        assert abs(weight_sum - 1.0) < 1e-6, f"Weights must sum to 1.0, got {weight_sum}"
        
        for level in range(num_levels):
            # L_ℓ^fused = w^tar * L_ℓ^tar + w^syn * L_ℓ^syn + w^gen * L_ℓ^gen
            fused_level = (w_target * target_pyramid[level] + 
                          w_synthetic * synthetic_pyramid[level] + 
                          w_prediction * prediction_pyramid[level])
            
            fused_pyramid.append(fused_level)
    
    return reconstruct_from_pyramid(fused_pyramid)


_mediapipe_face_mesh = None  # Module-level singleton to avoid re-spawning TFLite threads per call

def extract_head_pose_mediapipe(image_pil):
    """
    Extract accurate head pose angles (yaw, pitch, roll) using MediaPipe Face Mesh.
    
    Returns:
        np.array([yaw, pitch, roll]) in degrees, or None if face not detected
    """
    try:
        import mediapipe as mp
        import cv2
        
        global _mediapipe_face_mesh
        if _mediapipe_face_mesh is None:
            # Create once; reusing avoids re-spawning TFLite thread pool on every image,
            # which was causing ~2x denoising slowdown after the first image.
            _mediapipe_face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5
            )
        face_mesh = _mediapipe_face_mesh
        
        # Convert PIL to numpy (RGB)
        img_np = np.array(image_pil)
        
        # Process image
        results = face_mesh.process(img_np)
        
        if results.multi_face_landmarks:
            # Get 3D landmarks
            landmarks = results.multi_face_landmarks[0]
            
            # Key facial points for pose estimation
            h, w = img_np.shape[:2]
            
            # Define 6 key points for PnP pose estimation
            # Nose tip, chin, left eye corner, right eye corner, left mouth corner, right mouth corner
            image_points = np.array([
                (landmarks.landmark[1].x * w, landmarks.landmark[1].y * h),      # Nose tip
                (landmarks.landmark[152].x * w, landmarks.landmark[152].y * h),  # Chin
                (landmarks.landmark[33].x * w, landmarks.landmark[33].y * h),    # Left eye corner
                (landmarks.landmark[263].x * w, landmarks.landmark[263].y * h),  # Right eye corner
                (landmarks.landmark[61].x * w, landmarks.landmark[61].y * h),    # Left mouth corner
                (landmarks.landmark[291].x * w, landmarks.landmark[291].y * h)   # Right mouth corner
            ], dtype="double")
            
            # 3D model points (generic face model in cm)
            model_points = np.array([
                (0.0, 0.0, 0.0),          # Nose tip
                (0.0, -6.3, -1.2),        # Chin
                (-4.3, 3.2, -1.8),        # Left eye corner
                (4.3, 3.2, -1.8),         # Right eye corner
                (-2.9, -2.8, -1.2),       # Left mouth corner
                (2.9, -2.8, -1.2)         # Right mouth corner
            ])
            
            # Camera internals (approximate)
            focal_length = w
            center = (w/2, h/2)
            camera_matrix = np.array([
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1]
            ], dtype="double")
            
            dist_coeffs = np.zeros((4,1))
            
            # Solve PnP to get rotation vector
            success, rotation_vector, translation_vector = cv2.solvePnP(
                model_points, image_points, camera_matrix, dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            
            if success:
                # Convert rotation vector to rotation matrix
                rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
                
                # Extract Euler angles from rotation matrix
                # Calculate yaw, pitch, roll
                sy = np.sqrt(rotation_matrix[0,0]**2 + rotation_matrix[1,0]**2)
                singular = sy < 1e-6
                
                if not singular:
                    pitch = np.arctan2(-rotation_matrix[2,0], sy) * 180 / np.pi
                    yaw = np.arctan2(rotation_matrix[1,0], rotation_matrix[0,0]) * 180 / np.pi
                    roll = np.arctan2(rotation_matrix[2,1], rotation_matrix[2,2]) * 180 / np.pi
                else:
                    pitch = np.arctan2(-rotation_matrix[2,0], sy) * 180 / np.pi
                    yaw = np.arctan2(-rotation_matrix[1,2], rotation_matrix[1,1]) * 180 / np.pi
                    roll = 0
                
                return np.array([yaw, pitch, roll])
    
    except ImportError:
        print("⚠️  MediaPipe not installed. Install with: pip install mediapipe")
        print("   Falling back to simple geometric estimation...")
    except Exception as e:
        print(f"⚠️  MediaPipe pose extraction failed: {e}")
    
    # Fallback to simple method
    return extract_head_pose_simple(image_pil)


def extract_head_pose_simple(image_pil):
    """
    Simple fallback pose estimation using face bounding box position.
    Less accurate but works without MediaPipe.
    """
    try:
        import cv2
        
        # Convert PIL to numpy array
        img_np = np.array(image_pil)
        if img_np.shape[2] == 3:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        
        # Simple geometric estimation using OpenCV face detection
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        gray = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY) if len(img_np.shape) == 3 else img_np
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) > 0:
            x, y, w, h = faces[0]
            center_x = (x + w/2) / img_np.shape[1]
            center_y = (y + h/2) / img_np.shape[0]
            
            # Rough approximation
            yaw = (center_x - 0.5) * 60
            pitch = (center_y - 0.5) * 40
            roll = 0
            
            return np.array([yaw, pitch, roll])
    except:
        pass
    
    # Ultimate fallback: neutral pose
    return np.array([0.0, 0.0, 0.0])


def extract_head_pose_hopenet(image_pil, pose_model=None):
    """
    Extract head pose angles - wrapper that tries MediaPipe first, then fallback.
    """
    return extract_head_pose_mediapipe(image_pil)


def select_pose_aware_prototype_geometric(target_img, prototype_poses, device, top_n=5, cached_pose=None):
    """
    Select a prototype based on geometric pose similarity (yaw, pitch, roll).

    Finds the top-N closest prototypes by L2 distance in pose-angle space, then
    randomly samples one from that pool. This balances pose-matching accuracy with
    diversity (avoids always picking the exact same prototype for similar targets).

    Args:
        target_img: Target image tensor (B, C, H, W) in range [-1, 1]
        prototype_poses: List of K pose vectors [yaw, pitch, roll]
        device: torch device
        top_n: Candidate pool size. Clamped to min(top_n, K) automatically.
        cached_pose: Pre-computed pose array [yaw, pitch, roll] (skips FaceMesh call when provided).

    Returns:
        selected_idx: Index of the selected prototype (0 to K-1)
        distance: Pose distance of the selected prototype
    """
    if cached_pose is not None:
        target_pose = cached_pose
    else:
        # Cache miss: FaceMesh may have been shut down after precompute.
        # Use neutral pose (frontal face) as a safe fallback instead of
        # restarting the TFLite thread pool during denoising.
        target_pose = np.array([0.0, 0.0, 0.0])

    # Compute L2 distance to each prototype pose
    distances = []
    for proto_pose in prototype_poses:
        if proto_pose is None:
            distances.append(float('inf'))
        else:
            distances.append(np.linalg.norm(target_pose - proto_pose))

    # Top-N nearest → sorted pool (closest first); start at rank-0, cycle during denoising
    distances_arr = np.array(distances)
    n_finite = int(np.sum(np.isfinite(distances_arr)))
    top_n_actual = max(1, min(top_n, n_finite))
    top_indices = list(np.argsort(distances_arr)[:top_n_actual])  # rank-0 = best match
    selected_idx = int(top_indices[0])  # Start with rank-0 (closest pose)

    return selected_idx, distances[selected_idx], top_indices


def select_pose_aware_prototype_clip(target_img, prototype_clip_embeddings, clip_model, processor, device, top_n=5):
    """
    Select a prototype from K options based on CLIP semantic similarity.

    Finds the top-N most similar prototypes by cosine similarity, then randomly
    samples one from that pool. This reduces the frontal-face bias of pure argmax
    while still favouring semantically close prototypes.

    WARNING: CLIP embeddings can be biased toward frontal, well-lit faces.
    Prefer --use_geometric_pose for better prototype distribution.

    Args:
        target_img: Target image tensor (B, C, H, W) in range [-1, 1]
        prototype_clip_embeddings: List of K CLIP embeddings (each normalized)
        clip_model: CLIP model for computing target embedding
        processor: CLIP processor for preprocessing
        device: torch device
        top_n: Candidate pool size. Clamped to min(top_n, K) automatically.

    Returns:
        selected_idx: Index of the selected prototype (0 to K-1)
        similarity_score: Cosine similarity of the selected prototype
    """
    # Convert target from [-1, 1] to PIL image for CLIP processor
    target_pil = transforms.ToPILImage()((target_img[0].cpu() + 1) / 2)

    # Compute CLIP embedding for target
    inputs = processor(images=target_pil, return_tensors="pt").to(device)
    with torch.no_grad():
        target_features = clip_model.get_image_features(**inputs)
        target_embedding = F.normalize(target_features, p=2, dim=-1)

    # Compute cosine similarity with each prototype
    similarities = []
    for proto_emb in prototype_clip_embeddings:
        proto_emb = proto_emb.to(device)
        similarities.append(torch.sum(target_embedding * proto_emb).item())

    # Top-N most similar → sorted pool (highest first); start at rank-0, cycle during denoising
    similarities_arr = np.array(similarities)
    top_n_actual = max(1, min(top_n, len(similarities_arr)))
    top_indices = list(np.argsort(similarities_arr)[::-1][:top_n_actual])  # rank-0 = best match
    selected_idx = int(top_indices[0])  # Start with rank-0 (most similar)

    return selected_idx, similarities[selected_idx], top_indices


# Alias for backward compatibility
select_pose_aware_prototype = select_pose_aware_prototype_clip


def get_adaptive_k(num_images, max_k=25):
    """
    Return the number of prototypes to generate based on class size tiers.
    Larger classes get more prototypes for better pose/appearance diversity.

    Tiers:
        <  15 images → 5 prototypes
        15–30        → 10 prototypes
        30–60        → 15 prototypes
        60–100       → 20 prototypes
        > 100        → 25 prototypes  (capped at max_k)
    """
    if num_images < 15:
        k = 5
    elif num_images <= 30:
        k = 10
    elif num_images <= 60:
        k = 15
    elif num_images <= 100:
        k = 20
    else:
        k = 25
    return min(k, max_k)


def generate_synthetic_prototypes(model, scheduler, vae, textencoder, tokenizer, 
                                   unique_classes, k_generations, time_steps, 
                                   device, scale_factor, pyramid_levels, save_dir,
                                   prototype_steps=250, class_counts=None,
                                   rotate_prototypes=False, latent_fusion=False, 
                                   clip_model=None, processor=None, pose_aware_selection=False):
    """
    OFFLINE PHASE: Generate synthetic prototypes for each demographic class.
    
    For each class:
    1. Run diffusion k times with the class text prompt
    2. If rotate_prototypes=False: Average the k generated faces to create one prototype
       If rotate_prototypes=True: Store all k prototypes separately for rotation
    3. Compute and store Laplacian pyramid(s)
    4. If pose_aware_selection: Compute and store CLIP image embeddings for pose matching
    
    Args:
        model: Diffusion UNet model
        scheduler: Noise scheduler
        vae: VAE for encoding/decoding
        textencoder: CLIP text encoder
        tokenizer: CLIP tokenizer
        unique_classes: List of unique demographic class strings
        k_generations: Maximum prototype cap per class. Actual K is computed by get_adaptive_k().
        time_steps: Total number of diffusion timesteps (for scheduler)
        device: torch device
        scale_factor: VAE latent scaling factor
        pyramid_levels: Number of Laplacian pyramid levels
        save_dir: Directory to save prototypes
        prototype_steps: Number of steps to actually use for generation (can be < time_steps for speed)
        class_counts: Dict mapping class_key to number of images (used to compute adaptive K per class)
        rotate_prototypes: If True, store K distinct prototypes; if False, average into one
        latent_fusion: If True, store latent pyramids; if False, store image pyramids
        clip_model: CLIP model for computing image embeddings (required if pose_aware_selection=True)
        processor: CLIP processor for preprocessing images (required if pose_aware_selection=True)
        pose_aware_selection: If True, compute and store CLIP embeddings for pose-aware prototype selection
    
    Returns:
        dict: {class_key: {'pyramid': list or list[list], 'image': torch.Tensor or list[torch.Tensor], 
                           'clip_embeddings': torch.Tensor (optional)}}
    """
    print("\n" + "="*80)
    print("OFFLINE PROTOTYPE GENERATION")
    print("="*80)
    print(f"Total classes: {len(unique_classes)}")
    print(f"Diffusion steps per prototype: {prototype_steps} (reduced from {time_steps} for efficiency)")
    
    if rotate_prototypes:
        print(f"🔄 K-Rotation ENABLED: Adaptive K (5–25) distinct prototypes per class (no averaging)")
        print(f"   → Larger classes get more prototypes for better pose/appearance diversity")
    else:
        print(f"📊 Averaging ENABLED: Adaptive K faces per class, averaging into 1 prototype")
    
    if latent_fusion:
        print(f"⚡ Latent-space fusion ENABLED: Storing latent pyramids (4x32x32)")
        print(f"   → 2-3x speedup by eliminating VAE decode/encode in fusion loop")
    else:
        print(f"🖼️  Image-space fusion: Storing image pyramids (3x128x128)")
    
    if pose_aware_selection:
        if clip_model is None or processor is None:
            raise ValueError("pose_aware_selection requires clip_model and processor to be provided!")
        print(f"🎯 Pose-Aware Selection ENABLED: Computing CLIP embeddings for intelligent prototype matching")
        print(f"   → Will select prototype with highest pose similarity to target (+5-7% utility expected)")
    
    print(f"📊 Adaptive K tiers (max cap={k_generations}):")
    print(f"    < 15 images →  5 prototypes")
    print(f"   15–30 images → 10 prototypes")
    print(f"   30–60 images → 15 prototypes")
    print(f"  60–100 images → 20 prototypes")
    print(f"   > 100 images → 25 prototypes")

    print("="*80 + "\n")
    
    os.makedirs(save_dir, exist_ok=True)
    prototype_library = {}
    
    model.eval()
    
    for class_idx, class_key in enumerate(tqdm(unique_classes, desc="Generating prototypes")):
        print(f"\nProcessing class {class_idx+1}/{len(unique_classes)}: {class_key}")
        
        # Determine K for this class using adaptive tier scheme
        num_images = class_counts.get(class_key, 0) if class_counts else 0
        current_k = get_adaptive_k(num_images, max_k=k_generations)
        print(f"  Class has {num_images} images → adaptive K={current_k} prototypes")
        
        # Generate k faces for this class
        generated_faces = []
        generated_latents = []
        
        for gen_idx in range(current_k):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Prepare text embedding
            inputs = tokenizer(
                [class_key],
                padding="max_length",
                truncation=True,
                max_length=77,
                return_tensors="pt"
            ).to(device)
            
            with torch.no_grad():
                text_embeddings = textencoder(**inputs).last_hidden_state
            
            dummy_img_embeddings = torch.zeros(1, 77, 1024, device=device)
            
            # Start from random noise
            latent_shape = (1, 4, 32, 32)
            xt = torch.randn(latent_shape, device=device)
            
            # Reverse diffusion with reduced steps
            step_indices = torch.linspace(time_steps - 1, 0, prototype_steps, dtype=torch.long)
            
            with torch.no_grad():
                for i in step_indices:
                    i = i.item()
                    noise_pred = model(xt, torch.as_tensor(i).unsqueeze(0).to(device), 
                                      text_embeddings, dummy_img_embeddings, 1.0, 0.0)
                    xt, _ = scheduler.sample_prev_timestep(xt, noise_pred, torch.as_tensor(i).to(device))
                    
                    if i % 100 == 0 and torch.cuda.is_available():
                        torch.cuda.empty_cache()
            
            # Store latent if using latent fusion
            if latent_fusion:
                generated_latents.append(xt.cpu())
            
            # Decode to image
            with torch.no_grad():
                generated_img = vae.decode(xt / scale_factor)
                generated_img = torch.clamp(generated_img, -1, 1)
            
            generated_faces.append(generated_img.cpu())
            
            del xt, noise_pred, text_embeddings, dummy_img_embeddings, generated_img
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # Process prototypes based on rotation strategy
        if rotate_prototypes:
            # Store K distinct prototypes (no averaging)
            prototype_images = [face.to(device) for face in generated_faces]
            prototype_pyramids = []
            
            if latent_fusion:
                # Build latent pyramids for each prototype
                prototype_latents = [latent.to(device) for latent in generated_latents]
                for latent in prototype_latents:
                    pyramid = build_laplacian_pyramid_latent(latent, levels=pyramid_levels)
                    prototype_pyramids.append([level.cpu() for level in pyramid])
            else:
                # Build image pyramids for each prototype
                for face in prototype_images:
                    pyramid = build_laplacian_pyramid(face, levels=pyramid_levels)
                    prototype_pyramids.append([level.cpu() for level in pyramid])
            
            # Compute CLIP embeddings and/or pose angles for pose-aware selection
            clip_embeddings_list = None
            pose_angles_list = None
            
            if pose_aware_selection:
                clip_embeddings_list = []
                pose_angles_list = []
                
                for img in prototype_images:
                    # Convert from [-1, 1] to [0, 1] PIL image
                    img_pil = transforms.ToPILImage()((img[0].cpu() + 1) / 2)
                    
                    # Extract geometric pose (yaw, pitch, roll)
                    pose_angles = extract_head_pose_hopenet(img_pil)
                    pose_angles_list.append(pose_angles)
                    
                    # Process with CLIP (for backward compatibility)
                    inputs = processor(images=img_pil, return_tensors="pt").to(device)
                    with torch.no_grad():
                        outputs = clip_model.get_image_features(**inputs)
                        # Normalize embedding for cosine similarity
                        embedding = F.normalize(outputs, p=2, dim=-1)
                    clip_embeddings_list.append(embedding.cpu())
                
                print(f"  ✓ Computed CLIP embeddings and geometric poses for {current_k} prototypes")
            
            prototype_library[class_key] = {
                'pyramids': prototype_pyramids,  # List of K pyramids
                'images': [img.cpu() for img in prototype_images],  # List of K images
                'latents': [lat.cpu() for lat in prototype_latents] if latent_fusion else None,
                'clip_embeddings': clip_embeddings_list,  # List of K CLIP embeddings (or None)
                'pose_angles': pose_angles_list,  # List of K pose angle vectors (or None)
                'k': current_k
            }
            
            # Save visualization of all K prototypes
            for k_idx, img in enumerate(prototype_images):
                save_path = os.path.join(save_dir, f"{class_key.replace(' ', '_').replace(',', '')}_prototype_k{k_idx}.png")
                vis_img = (img[0].cpu() + 1) / 2
                vis_img = torch.clamp(vis_img * 255, 0, 255).to(torch.uint8)
                torchvision.transforms.ToPILImage()(vis_img).save(save_path)
            
            print(f"  ✓ Generated {current_k} distinct prototypes for: {class_key}")
            
        else:
            # Average K faces into one prototype (original behavior)
            generated_faces_tensor = torch.stack(generated_faces).to(device)
            avg_face = torch.mean(generated_faces_tensor, dim=0)
            
            del generated_faces_tensor
            generated_faces.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Compute pyramid of the averaged prototype
            if latent_fusion:
                # Average latents and build latent pyramid
                generated_latents_tensor = torch.stack(generated_latents).to(device)
                avg_latent = torch.mean(generated_latents_tensor, dim=0)
                with torch.no_grad():
                    prototype_pyramid = build_laplacian_pyramid_latent(avg_latent, levels=pyramid_levels)
                prototype_library[class_key] = {
                    'pyramid': [level.cpu() for level in prototype_pyramid],
                    'image': avg_face.cpu(),
                    'latent': avg_latent.cpu()
                }
            else:
                # Build image pyramid
                with torch.no_grad():
                    prototype_pyramid = build_laplacian_pyramid(avg_face, levels=pyramid_levels)
                prototype_library[class_key] = {
                    'pyramid': [level.cpu() for level in prototype_pyramid],
                    'image': avg_face.cpu()
                }
            
            # Save visualization
            save_path = os.path.join(save_dir, f"{class_key.replace(' ', '_').replace(',', '')}_prototype.png")
            vis_img = (avg_face[0].cpu() + 1) / 2
            vis_img = torch.clamp(vis_img * 255, 0, 255).to(torch.uint8)
            torchvision.transforms.ToPILImage()(vis_img).save(save_path)
            
            print(f"  ✓ Generated and saved averaged prototype for: {class_key}")
    
    # Save the entire library
    torch.save(prototype_library, os.path.join(save_dir, 'prototype_library.pt'))
    print(f"\n✓ Prototype library saved to: {save_dir}/prototype_library.pt")
    print("="*80 + "\n")
    
    return prototype_library

# ============================================================================
# MAIN EXECUTION
# ============================================================================
Image_size = 128
batch_size = 4
time_steps = 500
num_steps = time_steps

# ============================================================================
# FRAMEWORK CONFIGURATION
# ============================================================================
print("\n" + "="*80)
print("DONOR-FREE, TRAINING-FREE FACE ANONYMIZATION FRAMEWORK")
print("="*80)
print("Conditioning schedule: image 0.25→0.20→0.15→0.10→0.05 per 100 denoising steps")
print("Conditioning schedule: text  0.75→0.80→0.85→0.90→0.95 per 100 denoising steps")
print(f"K prototypes for fusion: adaptive tiers (5/10/15/20/25, cap={args.k_prototypes})")
print(f"Laplacian pyramid levels: {args.pyramid_levels}")
print(f"Fusion frequency: every {args.fusion_frequency} steps")

# Performance optimizations
if args.no_target_fusion:
    print(f"\n🔒 2-WAY FUSION: ENABLED (Maximum Privacy)")
    print(f"   → Target pyramid removed from fusion (w_target = 0.0)")
    print(f"   → Target guidance via model conditioning only (text + image embeddings)")
    print(f"   → Benefits: (1) No target leakage, (2) Faster, (3) Simpler fusion")

if args.latent_fusion:
    print(f"\n⚡ LATENT-SPACE FUSION: ENABLED (2-3x speedup)")
    print(f"   → Pyramids built in latent space (4x32x32)")
    print(f"   → Eliminates {500//args.fusion_frequency} VAE decode/encode cycles")

if args.rotate_prototypes:
    print(f"\n🔄 K-ROTATION: ENABLED (reduces within-class bias)")
    print(f"   → Adaptive K (5–25) distinct prototypes per class based on class size")
    if args.pose_aware_selection:
        method = "Geometric (yaw/pitch/roll)" if args.use_geometric_pose else "CLIP semantic similarity"
        print(f"   → Pose-aware selection: {method}")
        print(f"   → Top-5 pool ranked by similarity; cycles rank-0→rank-4 every {args.rotation_interval} steps")
    elif args.dynamic_prototype_rotation:
        print(f"   → Dynamic random rotation every {args.rotation_interval} steps (reduces synthetic dominance)")
    else:
        print(f"   → Static rotation every 100 steps")

if args.adaptive_synthetic_decay:
    decay_type = "EXPONENTIAL (rapid drop)" if args.exponential_decay else "LINEAR (gradual)"
    print(f"\n📉 ADAPTIVE SYNTHETIC DECAY: ENABLED ({decay_type})")
    print(f"   → Synthetic weight decays from 100% (step 499) to {int(args.min_synthetic_ratio*100)}% (step 0)")
    if args.exponential_decay:
        print(f"   → Exponential curve: drops to ~40% by step 300, ~15% by step 100")
    print(f"   → Strong anonymization early, natural quality late")

if args.stop_synthetic_at_step is not None:
    print(f"\n🚫 SYNTHETIC CUTOFF: ENABLED at step {args.stop_synthetic_at_step}")
    print(f"   → Steps {args.stop_synthetic_at_step}-499: Synthetic fusion active (demographic preservation)")
    print(f"   → Steps 0-{args.stop_synthetic_at_step-1}: PURE DIFFUSION (100% prediction, 0% synthetic)")
    print(f"   → Benefits: Demographics set early, quality refined late without synthetic copying")

if args.use_level_weights:
    print(f"\n🎛️  Level-Dependent Fusion: ENABLED")
    print(f"\nHigh-Frequency Weights (identity removal):")
    print(f"  - Target weight:      {args.high_freq_target:.2f}")
    print(f"  - Synthetic weight:   {args.high_freq_synthetic:.2f}")
    print(f"  - Prediction weight:  {args.high_freq_prediction:.2f}")
    print(f"\nLow-Frequency Weights (demographic preservation):")
    print(f"  - Target weight:      {args.low_freq_target:.2f}")
    print(f"  - Synthetic weight:   {args.low_freq_synthetic:.2f}")
    print(f"  - Prediction weight:  {args.low_freq_prediction:.2f}")
else:
    print(f"\n⚖️  Uniform Fusion: ENABLED (same weights for all levels)")
    print(f"\nPyramid Fusion Weights:")
    print(f"  - Target weight (w_tar):      {args.w_target:.2f}")
    print(f"  - Synthetic weight (w_syn):   {args.w_synthetic:.2f}")
    print(f"  - Prediction weight (w_gen):  {args.w_prediction:.2f}")
    print(f"  - Sum: {args.w_target + args.w_synthetic + args.w_prediction:.2f}")

print("="*80 + "\n")
# ============================================================================

# Compute image_weight (explicit arg takes priority)
if args.image_weight is not None:
    image_weight = args.image_weight
    # Validate sum <= 1.0
    if args.text_weight + image_weight > 1.0:
        print(f"⚠️  WARNING: text_weight ({args.text_weight}) + image_weight ({image_weight}) > 1.0")
        print(f"   → Normalizing to sum = 1.0")
        total = args.text_weight + image_weight
        args.text_weight /= total
        image_weight /= total
else:
    # Default: image_weight = 1.0 - text_weight
    image_weight = 1.0 - args.text_weight

# Adjust conditioning weights for 2-way fusion mode
if args.no_target_fusion and image_weight < 0.1:
    print(f"\n{'='*80}")
    print(f"⚠️  CRITICAL: Using --no_target_fusion with image_weight={image_weight:.2f}")
    print(f"{'='*80}")
    print(f"Issue: Target pyramid removed from fusion, but model has no target guidance!")
    print(f"       (image_weight too low for proper CLIP conditioning)")
    print(f"\nAuto-adjusting for proper 2-way fusion:")
    print(f"  text_weight:  {args.text_weight:.2f} → 0.7")
    print(f"  image_weight: {image_weight:.2f} → 0.3")
    print(f"\nRationale: With --no_target_fusion, target guidance MUST come from")
    print(f"           model conditioning (CLIP image embeddings), not fusion.")
    print(f"           image_weight=0.3 ensures model sees target for pose/utility.")
    print(f"{'='*80}\n")
    args.text_weight = 0.7
    image_weight = 0.3
elif args.no_target_fusion:
    print(f"\n✓ 2-way fusion with proper conditioning:")
    print(f"  text_weight:  {args.text_weight:.2f} (demographic guidance)")
    print(f"  image_weight: {image_weight:.2f} (target guidance via CLIP)\n")

dir_path = os.path.dirname(__file__)
dataset_name_pretrained_Diff = 'models'
dataset_name_pretrained_VAE = 'models'

dataset_name = 'MTF_Generated'

# Build folder name with frequency weights if level-dependent weights are enabled
folder_name = f"MTF128_imgW_{np.round(image_weight,3)}_kadaptive_pyr{args.pyramid_levels}"
if args.use_level_weights:
    # Add frequency weights to folder name: hs=high_synthetic, hp=high_prediction, ls=low_synthetic, lp=low_prediction
    folder_name += f"_hs{args.high_freq_synthetic:.2f}_hp{args.high_freq_prediction:.2f}_ls{args.low_freq_synthetic:.2f}_lp{args.low_freq_prediction:.2f}"

if args.direct_sr_fusion:
    folder_name += (f"_DirectSR_ht{args.high_freq_target:.2f}"
                    f"_lt{args.low_freq_target:.2f}")
# Keep Gaussian-initialized results separate from the original clean-latent baseline.
folder_name += f"_{args.scs_masking}_{args.scs_mode}"
Save_monitoring_path = os.path.join(dir_path, dataset_name, f"Testing_{time_steps}_steps_Laplacian_Pyramid_Matriyoshka_Syn300/{folder_name}")

if not os.path.exists(Save_monitoring_path):
    if not os.path.exists(os.path.join(dir_path, dataset_name)):
        os.makedirs(os.path.join(dir_path, dataset_name), exist_ok=True)
    os.makedirs(Save_monitoring_path, exist_ok=True)

scale_factor = 1


def _save_trajectory_frame(latent, filename, vae, scale_factor):
    """Save a single VAE-decoded diagnostic frame; never modify the sampling latent."""
    with torch.no_grad():
        decoded = vae.decode(latent.detach().float() / scale_factor)
        decoded = ((decoded.clamp(-1.0, 1.0) + 1.0) / 2.0).cpu()
        torchvision.utils.save_image(decoded, str(filename))


def _write_trajectory_overview(directory, timesteps):
    """Compact before/after contact sheet for ~25 representative steps."""
    from PIL import Image, ImageOps, ImageDraw
    selected = list(range(len(timesteps)))
    stride = max(1, (len(selected) + 24) // 25)
    selected = selected[::stride]
    if selected[-1] != len(timesteps)-1:
        selected.append(len(timesteps)-1)
    cell_w, cell_h = 160, 190
    canvas = Image.new('RGB', (2*cell_w, cell_h*len(selected)), 'white')
    draw = ImageDraw.Draw(canvas)
    for row, j in enumerate(selected):
        t = int(timesteps[j])
        for col, part in enumerate(('before', 'after')):
            fn = directory / f'step_{j:03d}_t{t:03d}_{part}.png'
            with Image.open(fn) as im:
                tile = im.convert('RGB').resize((128,128))
                canvas.paste(tile, (col*cell_w+16, row*cell_h+26))
            draw.text((col*cell_w+8, row*cell_h+5),
                      f't={t} | {part}', fill='black')
    canvas.save(directory / 'trajectory_overview.png')

Data_dir = "D:/Crises_groupFinal/LapDiff"
MTF_Train_data_dir = os.path.join(Data_dir, "Data/test/image")
MTF_Text_data_dir = os.path.join(Data_dir, "Data/test/prompt")

print('Data path: ', MTF_Text_data_dir)

# %%
image_path = sorted(glob(os.path.join(MTF_Train_data_dir, '*.*')))
text_path = sorted(glob(os.path.join(MTF_Text_data_dir, '*.*')))

image_path = sorted(list(image_path))
text_path = sorted(list(text_path))

print(f"Total samples of images: {len(image_path)}, Text samples: {len(text_path)}")
N_train = len(image_path)
print('image_path: ', image_path[:2])

# %%
print('text_path: ',text_path[:2])

# %%
# Visualization functions
def plot_random_train_images():
        n_images = 10
        n_cols = 5
        n_rows = 2

        fig, axes = plt.subplots(nrows=2, ncols=5, figsize=(15, 5))
        axes = axes.flatten()
        
        for i, ax in enumerate(axes):
            index = random.randint(0, N_train - 1)                
            image = Image.open(image_path[index])
            with open(text_path[index], "r", encoding="utf-8") as f:
                text = f.read().strip()
            ax.set_title(text[:25] + ': ' + str(len(text)), fontsize=10)        
            ax.imshow(image)
            plt.tight_layout()

def clean_prompt(raw_prompt, wrap=False):
    """
    Cleans a raw prompt by removing commas and underscores, 
    lowercasing, and optionally wrapping in a descriptive phrase.

    Args:
        raw_prompt (str): e.g. "Asian_chinese_korean, Female, Young"
        wrap (bool): If True, wraps the prompt in a sentence.

    Returns:
        str: Cleaned and formatted prompt
    """
    raw_prompt = raw_prompt.lower()
    cleaned = raw_prompt
    return f"a portrait of a {cleaned}" if wrap else cleaned

def clarify_prompt(prompt: str, field_order=("Race", "Gender", "Age")):
    """
    Convert a flat prompt like "White, young, female" → "Race: White, Age: Young, Gender: Female"
    """
    values = [word.strip().capitalize() for word in prompt.split(",")]
    assert len(values) == len(field_order), "Mismatch between fields and prompt values"
    return ", ".join([f"{k}: {v}" for k, v in zip(field_order, values)])

clip_model_name = "openai/clip-vit-large-patch14"
tokenizer = CLIPTokenizer.from_pretrained(clip_model_name)
processor = CLIPProcessor.from_pretrained(clip_model_name)

textencoder = CLIPTextModel.from_pretrained(clip_model_name).to(device) 
clip_model = CLIPModel.from_pretrained(clip_model_name, output_hidden_states=True).to(device) 

# Freeze CLIP weights
for param in clip_model.parameters():
    param.requires_grad = False
for param in textencoder.parameters():
    param.requires_grad = False
print("Loaded CLIP models successfully!")

# %%
class ConditionalImageDataset(Dataset):
    def __init__(self, img_dir, txt_dir, tokenizer, textencoder, transform=None):
        self.img_dir = img_dir
        self.txt_dir = txt_dir
        self.transform = transform
        self.tokenizer = tokenizer
        self.textencoder = textencoder        
        
    def __len__(self):
        return len(self.img_dir)

    def __getitem__(self, idx):
        img_idx = idx
        img_path = self.img_dir[img_idx]        
        image = Image.open(img_path).convert("RGB")
        image_name = os.path.basename(img_path)
        with open(self.txt_dir[img_idx], "r", encoding="utf-8") as f:
            lines = [line.strip() for _, line in zip(range(1), f) if line.strip()]
        prompt = " ".join(lines)
        with open(self.txt_dir[img_idx], "r", encoding="utf-8") as f:
            prompt = f.read().strip()  
        
        image = self.transform(image)
        tokenized_text = self.tokenizer(prompt, padding="max_length", truncation=True, max_length=77, return_tensors="pt")
        text_original = prompt     
        indexed_tokens = tokenized_text['input_ids'].squeeze(0)
        att_mask = tokenized_text['attention_mask'].squeeze(0)
        
        return image, tokenized_text, text_original, image_name,  indexed_tokens, att_mask

def load_and_transform_dataset():
    data_transforms = transforms.Compose([
        transforms.Resize((Image_size, Image_size), interpolation=transforms.InterpolationMode.LANCZOS),
        transforms.ToTensor(),
        transforms.Lambda(lambda t: (t * 2) - 1)
    ])          
    return ConditionalImageDataset(image_path, text_path, tokenizer=tokenizer, textencoder=textencoder, transform=data_transforms), tokenizer, textencoder

# Load dataset
train_dataset, tokenizer, textencoder = load_and_transform_dataset()
print('train_dataset: ', len(train_dataset))
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, num_workers=0, pin_memory=True)

# %%
def tensor_to_image(xt: torch.Tensor) -> Image:
    """
    Revert the transformations on the tensor and return corresponding Image
    """
    xt = xt.cpu()
    if len(xt.shape) == 4 and xt.shape[0] == 1:
        xt = xt.squeeze()
    
    reverse_transforms = transforms.Compose([
        transforms.Lambda(lambda t: (t + 1) / 2),
        transforms.Lambda(lambda t: t.permute(1, 2, 0)),
        transforms.Lambda(lambda t: t * 255.),
        transforms.Lambda(lambda t: t.numpy().astype(np.uint8)),
        transforms.ToPILImage(),
    ])
    return reverse_transforms(xt)

# %%
def show_images(dataset, num_images=10):
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.ravel()

    for i in range(num_images):
        idx = random.randint(0, len(dataset) - 1)
        img_tensor, tokenized_text, text_orig, _,_,_ = dataset[idx]
        img = tensor_to_image(img_tensor)
        input_ids = tokenized_text["input_ids"]
        text = tokenizer.decode(input_ids[0], skip_special_tokens=True)
        axes[i].set_title(text[:25] + ': ' + str(len(text)), fontsize=10)        
        axes[i].imshow(img)
        axes[i].axis('off')
    plt.show()
    plt.close()

# %%
vae = VAE(im_channels=3).to(device)
model = Unet(im_channels=4).to(device)

scheduler = LinearNoiseScheduler(num_timesteps=time_steps,
                            beta_start=1e-4,
                            beta_end=0.02,
                            ldm_scheduler=True)

# %%
im_size = Image_size // 2 ** sum([True, True])
x = torch.randn(1, 4, im_size, im_size).to(device)
t = torch.randint(0, 1000, (1,)).to(device)
cond = torch.randn(1, 77, 768).to(device)

# %%
if os.path.exists(os.path.join(dir_path, dataset_name_pretrained_VAE,'vae_autoencoder.pth')):        
    vae.load_state_dict(torch.load(os.path.join(dir_path, dataset_name_pretrained_VAE,
                                                'vae_autoencoder.pth'), map_location=device, weights_only=True))
    vae.eval()                   
    vae.float()                  
    for param in vae.parameters():
        param.requires_grad = False
    
    print('--Loaded vae checkpoint--')
else:
    print("There is no checkpoint of vae loaded")

# if os.path.exists(os.path.join(dir_path, dataset_name_pretrained_Diff, 'ddpm_ckpt_New_LessSteps500.pth')):
#     checkpoint = torch.load(os.path.join(dir_path, dataset_name_pretrained_Diff,
#                                                 'ddpm_ckpt_New_LessSteps500.pth'), map_location='cpu')
    
if os.path.exists(os.path.join(dir_path, dataset_name_pretrained_Diff, 'ddpm_500_Light.pth')):
    checkpoint = torch.load(os.path.join(dir_path, dataset_name_pretrained_Diff,
                                                'ddpm_500_Light.pth'), map_location='cpu', weights_only=False)
    from collections import OrderedDict

    state_dict = checkpoint['model_state_dict']

    # Remove 'module.' prefix if needed
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        new_key = k.replace("module.", "")
        new_state_dict[new_key] = v

    model.load_state_dict(new_state_dict)
    print("Diffusion model loaded successfully")
else:
    print("There is no checkpoint of diffusion model loaded")

# %%
# ============================================================================
# LOAD OR GENERATE SYNTHETIC PROTOTYPES
# ============================================================================
# Prototypes are image_weight-independent! Generated once from text prompts only
# Store in a shared location based on K, pyramid_levels, and prototype_steps
prototype_base_dir = os.path.join(dir_path, dataset_name, 'shared_synthetic_prototypes')
prototype_config_name = f'kadaptive_pyr{args.pyramid_levels}_steps{args.prototype_steps}'
if args.latent_fusion:
    prototype_config_name += '_latent'
prototype_save_dir = os.path.join(prototype_base_dir, prototype_config_name)
prototype_library_path = os.path.join(prototype_save_dir, 'prototype_library.pt')

print(f"\n{'='*80}")
print(f"📦 Prototype Configuration: {prototype_config_name}")
print(f"📂 Prototype Directory: {prototype_save_dir}")
print(f"💡 Note: Prototypes are image_weight-independent (reusable across experiments)")
print(f"{'='*80}\n")

if args.direct_sr_fusion and not os.path.exists(prototype_library_path):
    raise FileNotFoundError(
        f"Prototype bank missing: {prototype_library_path}. "
        "Generate/recover the bank separately before direct S/R fusion."
    )

if args.generate_prototypes or not os.path.exists(prototype_library_path):
    print("\n🔄 Generating synthetic prototypes (OFFLINE PHASE)...")
    
    # Get unique demographic classes from dataset and count images per class
    class_counts = {}
    for _, text_file in zip(image_path, text_path):
        with open(text_file, "r", encoding="utf-8") as f:
            prompt = f.read().strip().lower()
            class_counts[prompt] = class_counts.get(prompt, 0) + 1
    
    unique_classes = sorted(list(class_counts.keys()))
    print(f"Found {len(unique_classes)} unique demographic classes")
    print(f"\n📊 Class Distribution:")
    for class_key in unique_classes:
        count = class_counts[class_key]
        print(f"  {class_key:40s} → {count:4d} images")
    
    # Warn about small classes
    small_classes = {k: v for k, v in class_counts.items() if v < 10}
    if small_classes:
        print(f"\n⚠️  Classes with <10 images: {len(small_classes)}")
        for class_key, count in small_classes.items():
            print(f"    {class_key}: {count} images")
        print(f"\n💡 NOTE: Synthetic prototypes are donor-free (text-only generation),")
        print(f"   so small classes are handled correctly. No real images needed!")
    
    # Generate prototypes
    prototype_library = generate_synthetic_prototypes(
        model=model,
        scheduler=scheduler,
        vae=vae,
        textencoder=textencoder,
        tokenizer=tokenizer,
        unique_classes=unique_classes,
        k_generations=args.k_prototypes,
        time_steps=time_steps,
        device=device,
        scale_factor=scale_factor,
        pyramid_levels=args.pyramid_levels,
        save_dir=prototype_save_dir,
        prototype_steps=args.prototype_steps,
        class_counts=class_counts,
        rotate_prototypes=args.rotate_prototypes,
        latent_fusion=args.latent_fusion,
        clip_model=clip_model,
        processor=processor,
        pose_aware_selection=args.pose_aware_selection
    )
else:
    print(f"\n✓ Loading existing prototype library from: {prototype_library_path}")
    prototype_library = torch.load(prototype_library_path, map_location='cpu', weights_only=False)
    print(f"  Loaded {len(prototype_library)} prototypes")
    
    # Validate pose-aware selection requirements
    if args.pose_aware_selection and args.use_geometric_pose:
        # Check if prototypes have pose_angles
        sample_class = list(prototype_library.keys())[0]
        if prototype_library[sample_class].get('pose_angles') is None:
            print(f"\n{'='*80}")
            print(f"⚠️  WARNING: Prototypes missing pose_angles data!")
            print(f"{'='*80}")
            print(f"--pose_aware_selection with --use_geometric_pose requires prototypes")
            print(f"generated WITH --pose_aware_selection flag.")
            print(f"\nCurrent prototypes were generated WITHOUT pose data.")
            print(f"\nOptions:")
            print(f"  1. Regenerate prototypes WITH --pose_aware_selection")
            print(f"  2. Remove --use_geometric_pose (use CLIP-based selection)")
            print(f"  3. Remove --pose_aware_selection (use random selection)")
            print(f"\n→ Falling back to RANDOM prototype selection...")
            print(f"{'='*80}\n")
            args.pose_aware_selection = False  # Disable to prevent errors

# Move prototype pyramids to device
for class_key in prototype_library:
    if 'pyramids' in prototype_library[class_key]:
        # K-rotation mode: multiple pyramids
        prototype_library[class_key]['pyramids'] = [
            [level.to(device) for level in pyramid]
            for pyramid in prototype_library[class_key]['pyramids']
        ]
        if prototype_library[class_key].get('latents') is not None:
            prototype_library[class_key]['latents'] = [
                latent.to(device) for latent in prototype_library[class_key]['latents']
            ]
        if prototype_library[class_key].get('images') is not None:
            prototype_library[class_key]['images'] = [
                img.to(device) for img in prototype_library[class_key]['images']
            ]
        # CLIP embeddings stay on CPU for efficiency (only moved to GPU during selection)
        # They are already normalized, so no need to move unless being used
    else:
        # Averaging mode: single pyramid
        prototype_library[class_key]['pyramid'] = [
            level.to(device) for level in prototype_library[class_key]['pyramid']
        ]
        if 'latent' in prototype_library[class_key]:
            prototype_library[class_key]['latent'] = prototype_library[class_key]['latent'].to(device)
        if 'image' in prototype_library[class_key]:
            prototype_library[class_key]['image'] = prototype_library[class_key]['image'].to(device)

print("="*80 + "\n")
# ============================================================================
 
# %%
def organize_images_by_class(dataloader):
    """
    Organizes images by their demographic class based on prompts
    Returns a dictionary with class combinations as keys and lists of (image, prompt, img_name, person_id) tuples as values
    """
    class_images = {}
    
    for batch_idx, (images, _, prompts, img_names, _, _) in enumerate(dataloader):
        for img, prompt, img_name in zip(images, prompts, img_names):
            # Extract person ID from image name (assuming format: personID_*.*)
            person_id = os.path.splitext(os.path.basename(img_name))[0].split('_')[0]
            
            # Clean and standardize the prompt
            class_key = clean_prompt(prompt, wrap=False)
            if class_key not in class_images:
                class_images[class_key] = []
            class_images[class_key].append((img, prompt, img_name, person_id))
    
    return class_images


def sample_with_img(model, scheduler, vae, text_weight=None):
    model.eval()

    
    all_latents = []
    all_prompts = []
    all_image_names = []
    
    # Organize images by class first
    class_images = organize_images_by_class(train_dataloader)

    # -------------------------------------------------------------------------
    # PRE-COMPUTE all target image poses upfront (before any denoising starts).
    # This concentrates all FaceMesh / TFLite work into a single preprocessing
    # burst, after which the TFLite thread pool is allowed to fully idle.  The
    # result: every denoising batch runs without competing TFLite threads and
    # achieves consistent throughput (no fast-batch-0 / slow-batch-1+ pattern).
    # -------------------------------------------------------------------------
    _precomputed_target_poses = {}
    if args.pose_aware_selection and args.use_geometric_pose:
        print("\nPre-computing target image poses for all images (once, upfront)...")
        for _cls_key, _img_list in class_images.items():
            if _cls_key not in prototype_library or prototype_library[_cls_key].get('pose_angles') is None:
                continue
            for (_img_tensor, _prompt, _img_name, _person_id) in _img_list:
                _img_pil = transforms.ToPILImage()(
                    ((_img_tensor.cpu().float().clamp(-1, 1) + 1) / 2).clamp(0, 1)
                )
                _precomputed_target_poses[_img_name] = extract_head_pose_mediapipe(_img_pil)
        # Explicitly CLOSE the FaceMesh singleton so TFLite/XNNPACK shuts down its
        # thread pool entirely.  A sleep alone is not sufficient after 1000+ rapid
        # calls — threads are maximally warm and will spinlock for many seconds.
        global _mediapipe_face_mesh
        if _mediapipe_face_mesh is not None:
            try:
                _mediapipe_face_mesh.close()
            except Exception:
                pass
            _mediapipe_face_mesh = None
        print(f"  \u2713 Pre-computed {len(_precomputed_target_poses)} poses. "
              f"FaceMesh closed \u2014 TFLite threads terminated.")
        import time as _time_mod
        _time_mod.sleep(0.5)  # Brief OS reschedule pause
        print("  \u2713 Starting inference.\n")

    im_size = Image_size // 2 ** sum([True, True])
    step_values = torch.linspace(time_steps - 1, 0, num_steps, dtype=torch.long).tolist()
    step_batch_tensors = [torch.tensor([int(step)], device=device) for step in step_values]
    step_scalar_tensors = [torch.tensor(int(step), device=device) for step in step_values]
    
    start_batch = 0

    if start_batch > 0:
        print('Save_monitoring_path::::', Save_monitoring_path)
        latents_save_path = os.path.join(Save_monitoring_path, 'all_latents_with_meta.pt')
        if os.path.exists(latents_save_path):            
            data = torch.load(latents_save_path)
            all_latents.append(data['latents'])
            all_prompts.extend(data['prompts'])
            all_image_names.extend(data['image_names'])
            print(data['latents'].shape)
            print(data['prompts'][0])
            print(data['image_names'][0])
            print("Loaded existing data.")

    def get_conditioning_weights(timestep):
        if timestep >= 400:
            active_image_weight = 0.25
        elif timestep >= 300:
            active_image_weight = 0.20
        elif timestep >= 200:
            active_image_weight = 0.15
        elif timestep >= 100:
            active_image_weight = 0.10
        else:
            active_image_weight = 0.05

        active_text_weight = 1.0 - active_image_weight
        return active_text_weight, active_image_weight

    progress_bar = tqdm(train_dataloader)
    
    for batch_idx, (_, _, txt_original, batch_img_names, indexed_tokens, att_mask) in enumerate(progress_bar):
        if args.inspect_trajectory and batch_idx > 0:
            break  # One diagnostic batch; saves only its first image.
        batch_wall_start = timed_block_start()
        setup_time = 0.0
        prototype_time = 0.0
        clip_time = 0.0
        denoise_time = 0.0
        save_time = 0.0

        setup_start = timed_block_start()
        batch_images = []
        if batch_idx < start_batch:
            continue
        valid_txt = []
        valid_names = []
        batch_images = []

        for prompt, img_name in zip(txt_original, batch_img_names):
            class_key = clean_prompt(prompt, wrap=False)
            current_person_id = os.path.splitext(os.path.basename(img_name))[0].split('_')[0]

            if class_key not in class_images or not class_images[class_key]:
                print(f"[Skip] No images found for class: {class_key}")
                continue

            current_img_data = [
                (img, p, n, pid) for img, p, n, pid in class_images[class_key]
                if n == img_name
            ]

            if not current_img_data:
                print(f"[Skip] Image not found: {img_name}")
                continue

            original_img_tensor = current_img_data[0][0].float()
            merged_img = original_img_tensor.clone().clamp(-1, 1)

            batch_images.append(merged_img)
            valid_txt.append(prompt)
            valid_names.append(img_name)
        
        if not batch_images:
            continue
            
        # Convert list of images to tensor
        im = torch.stack(batch_images).to(device)
        inputs = tokenizer(
            valid_txt,
            padding="max_length",
            truncation=True,
            max_length=77,
            return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            text_embeddings = textencoder(**inputs).last_hidden_state
        batch_img_names = valid_names
        txt_original = valid_txt
        
        # Preprocess images to [0, 1] range for CLIP
        image_latents = im.clone().detach()
        
        # Ensure values are in [0, 1] range for CLIP processing
        if image_latents.min() < 0 or image_latents.max() > 1:
            if image_latents.min() >= -1 and image_latents.max() <= 1:
                image_latents = (image_latents + 1) / 2
            else:
                image_latents = (image_latents - image_latents.min()) / (image_latents.max() - image_latents.min())
        
        image_latents = image_latents.clamp(0, 1)
        
        # ============================================================================
        # Encode target image to latent space
        # ============================================================================
        im_for_vae = (image_latents * 2) - 1
        
        with torch.no_grad():
            vae_output = vae.encode(im_for_vae.float())
            if isinstance(vae_output, tuple):
                latent_z = vae_output[0].to(device) * scale_factor
            else:
                latent_z = vae_output.to(device) * scale_factor
        setup_time += timed_block_end(setup_start)
        
        # ============================================================================
        # ONLINE PHASE: Laplacian Pyramid Fusion During Reverse Diffusion
        # ============================================================================
        
        # Print configuration summary for first batch only
        if batch_idx == 0:
            print(f"\n{'='*80}")
            print(f"ANONYMIZATION CONFIGURATION")
            print(f"{'='*80}")
            print(f"Fusion Mode: {'2-way (synthetic + prediction)' if args.no_target_fusion else '3-way (target + synthetic + prediction)'}")
            print(f"Fusion Space: {'Latent (4×32×32)' if args.latent_fusion else 'Image (3×128×128)'}")
            print(f"Prototype Strategy: {'K-rotation (adaptive K=5–25)' if args.rotate_prototypes else 'Averaging'}")
            print(f"Conditioning Schedule: image 0.25→0.20→0.15→0.10→0.05 per 100 denoising steps")
            print(f"Conditioning Schedule: text  0.75→0.80→0.85→0.90→0.95 per 100 denoising steps")
            if args.rotate_prototypes and args.pose_aware_selection:
                if args.use_geometric_pose:
                    print(f"Prototype Selection: 🎯 Pose-Aware (Geometric: Yaw/Pitch/Roll)")
                else:
                    print(f"Prototype Selection: 🎯 Pose-Aware (CLIP semantic similarity)")
            elif args.rotate_prototypes:
                print(f"Prototype Selection: Random")
            if args.dynamic_prototype_rotation:
                print(f"Dynamic Rotation: ✅ Enabled (switches every {args.rotation_interval} steps)")
                print(f"   → Reduces synthetic dominance by using multiple prototypes")
            print(f"Pyramid Levels: {args.pyramid_levels}")
            print(f"Fusion Frequency: Every {args.fusion_frequency} steps")
            print(f"Text Weight Schedule: 0.75 → 0.80 → 0.85 → 0.90 → 0.95")
            print(f"Image Weight Schedule: 0.25 → 0.20 → 0.15 → 0.10 → 0.05")
            if args.use_level_weights:
                print(f"\nFrequency-Dependent Weights:")
                print(f"  High-freq: target={args.high_freq_target:.2f}, synthetic={args.high_freq_synthetic:.2f}, prediction={args.high_freq_prediction:.2f}")
                print(f"  Low-freq:  target={args.low_freq_target:.2f}, synthetic={args.low_freq_synthetic:.2f}, prediction={args.low_freq_prediction:.2f}")
            print(f"{'='*80}\n")
        
        # Prepare target pyramid (only if not using --no_target_fusion)
        target_pyramid = None
        if not args.no_target_fusion:
            if args.latent_fusion:
                # Build target pyramid in latent space (4x32x32)
                with torch.no_grad():
                    target_pyramid = build_laplacian_pyramid_latent(latent_z, levels=args.pyramid_levels)
            else:
                # Build target pyramid in image space (3x128x128) - original behavior
                with torch.no_grad():
                    target_pyramid = build_laplacian_pyramid(im_for_vae, levels=args.pyramid_levels)
        else:
            # No target fusion: target guidance comes purely from model conditioning
            # (text_embeddings + img_hidden_states already encode target information)
            print(f"  ℹ️  2-way fusion enabled: Target guidance via model conditioning only")
        
        # Get synthetic prototype pyramids for each image in the batch
        # Support both K-rotation (multiple prototypes) and averaging (single prototype)
        batch_synthetic_pyramids = []
        batch_prototype_indices = []  # For K-rotation: track which prototype to use at each step
        batch_pose_pools = []         # For pose-aware cycling: ranked top-N pool per image
        batch_pose_pool_cursors = []  # Current rank position in each image's pose pool
        prototype_start = timed_block_start()
        
        for idx, prompt in enumerate(txt_original):
            class_key = clean_prompt(prompt, wrap=False)
            if class_key not in prototype_library:
                print(f"⚠️ Warning: Class '{class_key}' not found in prototype library for image {batch_img_names[idx]}. Skipping batch...")
                batch_synthetic_pyramids = None
                break
            
            if args.rotate_prototypes:
                # K-rotation mode: select one of K prototypes for this image
                k_count = prototype_library[class_key]['k']
                
                if args.pose_aware_selection:
                    target_img = im_for_vae[idx].unsqueeze(0)  # Add batch dim
                    
                    # Choose selection method: geometric pose or CLIP embeddings
                    if args.use_geometric_pose and prototype_library[class_key].get('pose_angles') is not None:
                        # Geometric pose matching: rank top-min(5,K) by ascending distance; start rank-0
                        # Use pre-computed pose when available to avoid calling FaceMesh during the loop.
                        _cached_pose = _precomputed_target_poses.get(batch_img_names[idx])
                        selected_k, distance, pose_pool = select_pose_aware_prototype_geometric(
                            target_img,
                            prototype_library[class_key]['pose_angles'],
                            device,
                            top_n=min(5, k_count),
                            cached_pose=_cached_pose
                        )
                        if batch_idx == 0 and idx < 4:  # Log for first few images
                            print(f"  Image {idx}: Selected prototype {selected_k}/{k_count-1} "
                                  f"(pose dist: {distance:.2f}°, pool={pose_pool}, cycling every {args.rotation_interval} steps)")

                    elif prototype_library[class_key].get('clip_embeddings') is not None:
                        # CLIP-based selection: rank top-min(5,K) by descending similarity; start rank-0
                        selected_k, similarity, pose_pool = select_pose_aware_prototype_clip(
                            target_img,
                            prototype_library[class_key]['clip_embeddings'],
                            clip_model,
                            processor,
                            device,
                            top_n=min(5, k_count)
                        )
                        if batch_idx == 0 and idx < 4:  # Log for first few images
                            print(f"  Image {idx}: Selected prototype {selected_k}/{k_count-1} "
                                  f"(CLIP sim: {similarity:.4f}, pool={pose_pool}, cycling every {args.rotation_interval} steps)")
                    else:
                        # Fallback: single random prototype, no pool cycling
                        selected_k = np.random.randint(0, k_count)
                        pose_pool = [selected_k]
                        if batch_idx == 0 and idx < 4:
                            print(f"  Image {idx}: Selected prototype {selected_k}/{k_count-1} (random - no pose data)")

                    batch_pose_pools.append(pose_pool)
                    # First half: pick uniformly at random from pool[1..N-1] (non-best candidates)
                    # Second half: lock to pool[0] (best match)
                    if len(pose_pool) > 1:
                        cursor_start = int(np.random.randint(1, len(pose_pool)))  # random in [1, N-1]
                    else:
                        cursor_start = 0
                    selected_k = int(pose_pool[cursor_start])
                    batch_pose_pool_cursors.append(cursor_start)
                else:
                    # Random selection (original behavior)
                    selected_k = np.random.randint(0, k_count)
                    batch_pose_pools.append(None)       # No pose pool for random selection
                    batch_pose_pool_cursors.append(0)
                
                batch_prototype_indices.append((class_key, selected_k, k_count))
                batch_synthetic_pyramids.append(prototype_library[class_key]['pyramids'][selected_k])
            else:
                # Averaging mode: use single averaged prototype
                batch_synthetic_pyramids.append(prototype_library[class_key]['pyramid'])
        
        # Skip batch if any image's class is not in prototype library
        if batch_synthetic_pyramids is None:
            continue
        
        # Stack pyramids: each level becomes [batch_size, C, H, W]
        synthetic_pyramid = []
        for level_idx in range(args.pyramid_levels):
            level_batch = torch.stack([
                batch_synthetic_pyramids[img_idx][level_idx].squeeze(0) 
                if batch_synthetic_pyramids[img_idx][level_idx].dim() == 4 
                else batch_synthetic_pyramids[img_idx][level_idx]
                for img_idx in range(len(batch_synthetic_pyramids))
            ], dim=0)
            synthetic_pyramid.append(level_batch)
        prototype_time += timed_block_end(prototype_start)

        # DIRECT S/R FREQUENCY ABLATION: bypass UNet and scheduler entirely.
        if args.direct_sr_fusion:
            assert target_pyramid is not None, "Target pyramid is required for S/R fusion"
            assert args.latent_fusion, "Direct mode currently expects --latent_fusion"
            with torch.no_grad():
                fused_levels = []
                for level_idx in range(args.pyramid_levels):
                    if level_idx < args.pyramid_levels - 1:
                        wt, ws = args.high_freq_target, args.high_freq_synthetic
                    else:
                        wt, ws = args.low_freq_target, args.low_freq_synthetic
                    fused_levels.append(
                        wt * target_pyramid[level_idx] + ws * synthetic_pyramid[level_idx]
                    )
                fused_latent = reconstruct_from_pyramid(fused_levels)
                final_images = vae.decode(fused_latent / scale_factor).clamp(-1, 1)
                output_uint8 = (((final_images + 1) / 2) * 255).to(torch.uint8).cpu()

            for sample_idx, img_name in enumerate(batch_img_names):
                person_id = os.path.splitext(os.path.basename(img_name))[0].split('_')[0]
                person_folder = os.path.join(Save_monitoring_path, 'Generated_images', person_id)
                os.makedirs(person_folder, exist_ok=True)
                new_name = os.path.splitext(img_name)[0] + '_gen_0.png'
                output_image = torchvision.transforms.ToPILImage()(
                    output_uint8[sample_idx]
                )

                # Save inside the identity folder
                output_image.save(
                    os.path.join(person_folder, new_name)
                )

                # Save again in the general experiment folder
                output_image.save(
                    os.path.join(Save_monitoring_path, new_name)
                )

                output_image.close()
            all_latents.append(fused_latent.detach().cpu())
            all_prompts.extend(txt_original)
            all_image_names.extend(batch_img_names)
            latents_save_path = os.path.join(Save_monitoring_path, 'all_latents_with_meta.pt')
            torch.save({
                'latents': torch.cat(all_latents, dim=0),
                'prompts': all_prompts,
                'image_names': all_image_names
            }, latents_save_path)
            print(f"[DIRECT S/R] Batch {batch_idx+1}: saved {len(batch_img_names)} images; no reverse diffusion.")
            continue
        
        # Gaussian initialization for full conditional online reverse diffusion.
        # Original target image remains available through CLIP image conditioning.
        # Set random seeds

        xt = torch.randn_like(latent_z)

        inspect_this_batch = args.inspect_trajectory and batch_idx == 0
        if inspect_this_batch:
            from pathlib import Path
            trajectory_dir = Path(Save_monitoring_path) / 'online_500_step_trajectory'
            trajectory_dir.mkdir(parents=True, exist_ok=True)
            trajectory_rows = []
            trajectory_steps = []
            torchvision.utils.save_image(
                ((im_for_vae[:1].detach().clamp(-1, 1) + 1) / 2).cpu(),
                str(trajectory_dir / 'original_target.png')
            )
            _save_trajectory_frame(xt[:1], trajectory_dir / 'initial_gaussian_latent_decode.png', vae, scale_factor)
            torch.save(xt[:1].detach().cpu(), trajectory_dir / 'initial_latent.pt')
            with open(trajectory_dir / 'configuration.json', 'w', encoding='utf-8') as fp:
                json.dump({
                    'original_filename': os.path.basename(batch_img_names[0]),
                    'initialization': 'xt = torch.randn_like(latent_z) (Gaussian initial latent)',
                    'steps': len(step_values),
                    'fusion_frequency': args.fusion_frequency,
                    'stop_synthetic_at_step': args.stop_synthetic_at_step,
                    'latent_fusion': args.latent_fusion,
                    'no_target_fusion': args.no_target_fusion,
                    'use_level_weights': args.use_level_weights,
                    'rotation_interval': args.rotation_interval,
                    'scs_masking': args.scs_masking,
                    'scs_mode': args.scs_mode,
                    'frame_order': 'step_000 is first reverse update (t=499); step_499 is final (t=0)',
                    'note': 'Frames are VAE decodes of intermediate latents, not predicted clean images.'
                }, fp, indent=2)
            print(f'\n[TRAJECTORY] Saving 500 steps for first image to: {trajectory_dir}\n')
        # ============================================================================
        
        # ============================================================================
        # VISUALIZATION: Save pyramid and prototype samples for first batch
        # ============================================================================
        if batch_idx == 0:
            vis_save_dir = os.path.join(Save_monitoring_path, 'visualization_samples')
            os.makedirs(vis_save_dir, exist_ok=True)
            
            print(f"\n{'='*80}")
            print(f"📸 SAVING VISUALIZATION SAMPLES (First Batch)")
            print(f"{'='*80}")
            
            # Save original target images
            for i in range(min(4, len(batch_img_names))):  # Save first 4 images
                img_name = batch_img_names[i]
                prompt = txt_original[i]
                
                # Original image
                orig_img = (im_for_vae[i].cpu() + 1) / 2
                orig_img = torch.clamp(orig_img * 255, 0, 255).to(torch.uint8)
                torchvision.transforms.ToPILImage()(orig_img).save(
                    os.path.join(vis_save_dir, f'{i:02d}_a_original_{os.path.basename(img_name)}')
                )
                
                # Synthetic prototype for this class
                class_key = clean_prompt(prompt, wrap=False)
                if class_key in prototype_library:
                    if args.rotate_prototypes:
                        # K-rotation: show the first prototype
                        proto_img = (prototype_library[class_key]['images'][0][0].cpu() + 1) / 2
                    else:
                        proto_img = (prototype_library[class_key]['image'][0].cpu() + 1) / 2
                    proto_img = torch.clamp(proto_img * 255, 0, 255).to(torch.uint8)
                    torchvision.transforms.ToPILImage()(proto_img).save(
                        os.path.join(vis_save_dir, f'{i:02d}_b_synthetic_prototype_{class_key.replace(", ", "_")}.png')
                    )
                
                # Save target pyramid levels (individual images) - skip for latent fusion
                if not args.latent_fusion:
                    for level_idx in range(args.pyramid_levels):
                        pyramid_level = target_pyramid[level_idx][i].cpu()
                        # Normalize for visualization
                        pyr_vis = (pyramid_level - pyramid_level.min()) / (pyramid_level.max() - pyramid_level.min() + 1e-8)
                        pyr_vis = torch.clamp(pyr_vis * 255, 0, 255).to(torch.uint8)
                        torchvision.transforms.ToPILImage()(pyr_vis).save(
                            os.path.join(vis_save_dir, f'{i:02d}_c_target_pyramid_level{level_idx}.png')
                        )
                
                # Save synthetic pyramid levels (individual images) - skip for latent fusion
                if not args.latent_fusion:
                    for level_idx in range(args.pyramid_levels):
                        syn_pyramid_level = batch_synthetic_pyramids[i][level_idx].cpu()
                        # Remove batch dimension if present (prototype pyramids have shape [1, C, H, W])
                        if syn_pyramid_level.dim() == 4:
                            syn_pyramid_level = syn_pyramid_level.squeeze(0)
                        syn_vis = (syn_pyramid_level - syn_pyramid_level.min()) / (syn_pyramid_level.max() - syn_pyramid_level.min() + 1e-8)
                        syn_vis = torch.clamp(syn_vis * 255, 0, 255).to(torch.uint8)
                        torchvision.transforms.ToPILImage()(syn_vis).save(
                            os.path.join(vis_save_dir, f'{i:02d}_d_synthetic_pyramid_level{level_idx}.png')
                        )
                
                # Create pyramid level comparison plot (first image only) - skip for latent fusion
                if i == 0 and not args.latent_fusion:
                    visualize_pyramid_levels(
                        [target_pyramid[l][0] for l in range(args.pyramid_levels)],
                        os.path.join(vis_save_dir, f'{i:02d}_target_pyramid_levels_comparison.png'),
                        f"Target Pyramid - {args.pyramid_levels} Levels"
                    )
                    # Squeeze batch dimension from synthetic pyramid (stored as [1, C, H, W])
                    synthetic_pyramid_for_vis = [
                        batch_synthetic_pyramids[0][l].squeeze(0) if batch_synthetic_pyramids[0][l].dim() == 4 
                        else batch_synthetic_pyramids[0][l] 
                        for l in range(args.pyramid_levels)
                    ]
                    visualize_pyramid_levels(
                        synthetic_pyramid_for_vis,
                        os.path.join(vis_save_dir, f'{i:02d}_synthetic_pyramid_levels_comparison.png'),
                        f"Synthetic Pyramid - {args.pyramid_levels} Levels ({class_key})"
                    )
                
                print(f"  ✓ Saved visualizations for image {i}: {os.path.basename(img_name)} ({class_key})")
            
            print(f"  ✓ Saved pyramid level comparison plots")
            print(f"{'='*80}\n")
        # ============================================================================
        
        # Process with CLIP
        clip_start = timed_block_start()
        inputs = processor(text=txt_original, images=image_latents, return_tensors="pt", truncation=True, padding=True, do_rescale=False).to(device)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        pixel_values = F.interpolate(image_latents, size=(224, 224), mode='bilinear', align_corners=False)
        
        with torch.no_grad():
            outputs = clip_model(**inputs)
            vision_outputs = clip_model.vision_model(pixel_values=pixel_values, output_hidden_states=True)
            img_hidden_states = vision_outputs.hidden_states[-1]
        clip_time += timed_block_end(clip_start)
        
        denoise_start = timed_block_start()
        for step_idx, i in enumerate(tqdm(step_values, desc="Denoising with Laplacian Fusion")):
            timestep_batch = step_batch_tensors[step_idx]
            timestep_scalar = step_scalar_tensors[step_idx]
            active_text_weight, active_image_weight = get_conditioning_weights(i)

            if text_embeddings.shape[0] != img_hidden_states.shape[0]:
                min_batch = min(text_embeddings.shape[0], img_hidden_states.shape[0])
                text_embeddings = text_embeddings[:min_batch]
                img_hidden_states = img_hidden_states[:min_batch]
                xt = xt[:min_batch]
                batch_img_names = batch_img_names[:min_batch]
                txt_original = txt_original[:min_batch]
                print(f"⚠️ Batch size mismatch. Truncating to {min_batch}.")

            if batch_idx == 0 and i in [499, 399, 299, 199, 99]:
                print(f"\n  🎛️ Step {i}: text_weight={active_text_weight:.2f}, image_weight={active_image_weight:.2f}")
            
            # ============================================================================
            # ADAPTIVE LAPLACIAN PYRAMID FUSION
            # Apply fusion selectively based on --fusion_frequency for efficiency
            # ============================================================================
            
            # Determine if we should apply fusion at this timestep
            apply_fusion = (
                i >= 450 or  # Always fuse in early denoising (high noise, strong anonymization needed)
                i <= 50 or   # Always fuse in final steps (quality refinement)
                i % args.fusion_frequency == 0  # Periodic fusion based on frequency setting
            )
            
            # ── POSE-AWARE POOL CYCLING (first half: uniform random top-4, last: best match) ──
            # Steps 499→(halfway+1): every rotation_interval steps, pick uniformly at
            #   random from pool[1..N-1] (the non-best top-N candidates).
            # Step halfway (=last active synthetic step): snap to pool[0] (best match).
            # Steps (halfway-1)→0: locked at pool[0] — no prototype change.
            # Note: halfway == stop_synthetic_at_step so pool[0] is used on the final
            #   synthetic fusion step before the cutoff disables it.
            if args.pose_aware_selection and args.rotate_prototypes and i > 0:
                halfway = num_steps // 2
                needs_restack = False
                for idx in range(len(batch_prototype_indices)):
                    pool = batch_pose_pools[idx]
                    if pool is None or len(pool) <= 1:
                        continue
                    class_key, current_k, k_count = batch_prototype_indices[idx]

                    if i > halfway and i % args.rotation_interval == 0:
                        # First half (strictly above halfway): random from pool[1..N-1]
                        rand_cursor = int(np.random.randint(1, len(pool)))
                        batch_pose_pool_cursors[idx] = rand_cursor
                        new_k = int(pool[rand_cursor])
                        half_label = f"1st-half rand-rank-{rand_cursor}/{len(pool)-1}"
                    elif i == halfway and batch_pose_pool_cursors[idx] != 0:
                        # Transition at halfway: snap to pool[0] (best match).
                        # This is the last active synthetic step — ensures best prototype
                        # is the one actually fused before the cutoff.
                        batch_pose_pool_cursors[idx] = 0
                        new_k = int(pool[0])
                        half_label = "transition→rank-0 (best, last synthetic step)"
                    else:
                        continue  # Below halfway or non-rotation step: no change

                    if new_k != current_k:
                        batch_prototype_indices[idx] = (class_key, new_k, k_count)
                        batch_synthetic_pyramids[idx] = prototype_library[class_key]['pyramids'][new_k]
                        needs_restack = True
                        if batch_idx == 0 and idx < 4:
                            print(f"  🎯 Step {i}: Image {idx} [{half_label}] "
                                  f"→ prototype {new_k}/{k_count-1}")

                if needs_restack:
                    synthetic_pyramid = []
                    for level_idx in range(args.pyramid_levels):
                        level_batch = torch.stack([
                            batch_synthetic_pyramids[img_idx][level_idx].squeeze(0)
                            if batch_synthetic_pyramids[img_idx][level_idx].dim() == 4
                            else batch_synthetic_pyramids[img_idx][level_idx]
                            for img_idx in range(len(batch_synthetic_pyramids))
                        ], dim=0)
                        synthetic_pyramid.append(level_batch)

            # Dynamic prototype rotation during denoising (reduces synthetic dominance)
            if args.dynamic_prototype_rotation and args.rotate_prototypes and apply_fusion and i % args.rotation_interval == 0 and i > 0:
                # Rotate to different prototypes to add diversity and reduce single-prototype dominance
                if batch_idx == 0 and i in [400, 300, 200, 100]:  # Log only at key timesteps for first batch
                    print(f"\n  🔄 Step {i}: Rotating prototypes (interval={args.rotation_interval})")
                
                for idx, (class_key, current_k, k_count) in enumerate(batch_prototype_indices):
                    if k_count > 1:  # Only rotate if we have multiple prototypes
                        # Strategy: Cycle through prototypes sequentially for diversity
                        # This ensures each identity uses ALL K prototypes during denoising
                        new_k = (current_k + 1) % k_count
                        batch_prototype_indices[idx] = (class_key, new_k, k_count)
                        batch_synthetic_pyramids[idx] = prototype_library[class_key]['pyramids'][new_k]
                        
                        if batch_idx == 0 and idx < 2 and i in [400, 300, 200, 100]:  # Log first 2 images
                            print(f"    Image {idx} ({class_key}): {current_k} → {new_k}")
                
                # Re-stack synthetic pyramid with new prototypes
                synthetic_pyramid = []
                for level_idx in range(args.pyramid_levels):
                    level_batch = torch.stack([
                        batch_synthetic_pyramids[img_idx][level_idx].squeeze(0) 
                        if batch_synthetic_pyramids[img_idx][level_idx].dim() == 4 
                        else batch_synthetic_pyramids[img_idx][level_idx]
                        for img_idx in range(len(batch_synthetic_pyramids))
                    ], dim=0)
                    synthetic_pyramid.append(level_batch)
            elif args.rotate_prototypes and not args.pose_aware_selection and apply_fusion and i % 100 == 0 and i > 0:
                # Original simple rotation (fallback if dynamic rotation not enabled)
                # Skipped when --pose_aware_selection is active: pose-matched prototype chosen
                # at the start must not be overridden by sequential cycling during denoising.
                for idx, (class_key, current_k, k_count) in enumerate(batch_prototype_indices):
                    new_k = (current_k + 1) % k_count
                    batch_prototype_indices[idx] = (class_key, new_k, k_count)
                    batch_synthetic_pyramids[idx] = prototype_library[class_key]['pyramids'][new_k]
                
                # Re-stack synthetic pyramid with new prototypes
                synthetic_pyramid = []
                for level_idx in range(args.pyramid_levels):
                    level_batch = torch.stack([
                        batch_synthetic_pyramids[img_idx][level_idx].squeeze(0) 
                        if batch_synthetic_pyramids[img_idx][level_idx].dim() == 4 
                        else batch_synthetic_pyramids[img_idx][level_idx]
                        for img_idx in range(len(batch_synthetic_pyramids))
                    ], dim=0)
                    synthetic_pyramid.append(level_batch)
            
            # SCS Masking and Mode Handling for the dimensionality of active image embeddings and where to start masking.
            # if args.scs_masking == 'no_scs':
            #     if args.scs_mode != 'full':
            #         active_dim = 768  # default full dimension if no SCS masking is applied
            #         args.scs_mode = 'full'
            #         print("SCS mode set to full with active_dim =", active_dim)
            #     else:
            #         active_dim = 768

            if args.scs_masking == "no_scs":
                active_dim = 768
            elif args.scs_masking == 'strong':
                if timestep_batch > 300:
                    active_dim = 128
                elif timestep_batch > 100:
                    active_dim = 256
                else:
                    active_dim = 512
            elif args.scs_masking == 'moderate':
                if timestep_batch > 300:
                    active_dim = 256
                elif timestep_batch > 100:
                    active_dim = 512
                else:
                    active_dim = 768
            elif args.scs_masking == 'mild':
                if timestep_batch > 300:
                    active_dim = 512
                else:
                    active_dim = 768
            else:
                raise ValueError(f"Unknown SCS masking strategy: {args.scs_masking}")


            # if args.scs_masking == "no_scs":
            #     active_dim = 768

            # elif args.scs_masking == "strong":
            #     if i > 300:
            #         active_dim = 128
            #     elif i > 100:
            #         active_dim = 256
            #     else:
            #         active_dim = 512

            # elif args.scs_masking == "moderate":
            #     if i > 300:
            #         active_dim = 256
            #     elif i > 100:
            #         active_dim = 512
            #     else:
            #         active_dim = 768

            # elif args.scs_masking == "mild":
            #     if i > 300:
            #         active_dim = 512
            #     else:
            #         active_dim = 768

            noise_pred = model(xt, timestep_batch,
                              text_embeddings, img_hidden_states,
                              active_text_weight, active_image_weight, active_dim=active_dim, mode=scs_mode, mask_on="image")
            
            # STEP 2: Update latent with scheduler (standard formula)
            xt, x0_pred = scheduler.sample_prev_timestep(xt, noise_pred, timestep_scalar)
            # Snapshot scheduler update BEFORE any optional pyramid fusion.
            if inspect_this_batch:
                pre_fusion_latent = xt[:1].detach().clone()
            
            if apply_fusion:
                # ====================================================================
                # SYNTHETIC CUTOFF CHECK (complete elimination after certain step)
                # ====================================================================
                use_synthetic_fusion = True
                if args.stop_synthetic_at_step is not None and i < args.stop_synthetic_at_step:
                    # Below cutoff step: DISABLE synthetic fusion entirely
                    # Let diffusion model run purely on text+image conditioning
                    use_synthetic_fusion = False
                    if batch_idx == 0 and i in [args.stop_synthetic_at_step - 1, 150, 100, 50]:
                        print(f"\n  🚫 Step {i}: Synthetic fusion DISABLED (below cutoff {args.stop_synthetic_at_step})")
                        print(f"     → Pure diffusion mode: 100% prediction, 0% synthetic")
                
                # ====================================================================
                # ADAPTIVE SYNTHETIC WEIGHT DECAY (reduces synthetic dominance)
                # Decay synthetic weight as denoising progresses: strong early, weak late
                # Only applied if synthetic fusion is still active
                # ====================================================================
                if use_synthetic_fusion and args.adaptive_synthetic_decay:
                    if args.exponential_decay:
                        # EXPONENTIAL DECAY (much more aggressive)
                        # Decay factor drops rapidly early, becomes minimal late
                        # Formula: min + (1 - min) * exp(-lambda * (1 - progress))
                        # This creates a curve that drops fast initially, then levels off
                        progress = (num_steps - 1 - i) / (num_steps - 1)  # 0.0 at step 499, 1.0 at step 0
                        lambda_decay = 3.0  # Controls steepness (higher = faster decay)
                        decay_factor = args.min_synthetic_ratio + (1.0 - args.min_synthetic_ratio) * np.exp(-lambda_decay * progress)
                        
                        # At step 499: progress=0.0 → decay_factor ≈ 1.0 (100%)
                        # At step 400: progress=0.2 → decay_factor ≈ 0.65 (65%)
                        # At step 300: progress=0.4 → decay_factor ≈ 0.40 (40%)
                        # At step 200: progress=0.6 → decay_factor ≈ 0.25 (25%)
                        # At step 100: progress=0.8 → decay_factor ≈ 0.15 (15%)
                        # At step 0:   progress=1.0 → decay_factor ≈ 0.10 (10% = min_ratio)
                    else:
                        # LINEAR DECAY (original, gentler)
                        # Step 499: decay_factor = 1.0 (full synthetic weight)
                        # Step 250: decay_factor = 0.55 (midpoint)
                        # Step 0:   decay_factor = min_synthetic_ratio (e.g., 0.1 = 10% synthetic weight)
                        decay_factor = args.min_synthetic_ratio + (1.0 - args.min_synthetic_ratio) * (i / (num_steps - 1))
                    
                    # Apply decay to synthetic weights
                    current_high_freq_synthetic = args.high_freq_synthetic * decay_factor
                    current_low_freq_synthetic = args.low_freq_synthetic * decay_factor
                    
                    # Renormalize weights to sum to 1.0
                    if args.no_target_fusion:
                        # 2-way: synthetic + prediction
                        high_sum = current_high_freq_synthetic + args.high_freq_prediction
                        low_sum = current_low_freq_synthetic + args.low_freq_prediction
                        current_high_freq_synthetic /= high_sum
                        current_high_freq_prediction = args.high_freq_prediction / high_sum
                        current_low_freq_synthetic /= low_sum
                        current_low_freq_prediction = args.low_freq_prediction / low_sum
                    else:
                        # 3-way: target + synthetic + prediction
                        high_sum = args.high_freq_target + current_high_freq_synthetic + args.high_freq_prediction
                        low_sum = args.low_freq_target + current_low_freq_synthetic + args.low_freq_prediction
                        current_high_freq_target = args.high_freq_target / high_sum
                        current_high_freq_synthetic /= high_sum
                        current_high_freq_prediction = args.high_freq_prediction / high_sum
                        current_low_freq_target = args.low_freq_target / low_sum
                        current_low_freq_synthetic /= low_sum
                        current_low_freq_prediction = args.low_freq_prediction / low_sum
                    
                    # Log decay at key timesteps
                    if batch_idx == 0 and i in [499, 400, 300, 200, 100, 50, 0]:
                        print(f"  📉 Step {i}: Synthetic decay={decay_factor:.2f} | "
                              f"High-freq syn={current_high_freq_synthetic:.3f}, Low-freq syn={current_low_freq_synthetic:.3f}")
                elif not use_synthetic_fusion:
                    # Synthetic fusion disabled: set weights to 0 (pure prediction)
                    current_high_freq_synthetic = 0.0
                    current_low_freq_synthetic = 0.0
                    current_high_freq_prediction = 1.0
                    current_low_freq_prediction = 1.0
                    if not args.no_target_fusion:
                        current_high_freq_target = 0.0
                        current_low_freq_target = 0.0
                else:
                    # No decay: use original weights
                    current_high_freq_synthetic = args.high_freq_synthetic
                    current_low_freq_synthetic = args.low_freq_synthetic
                    if args.no_target_fusion:
                        current_high_freq_prediction = args.high_freq_prediction
                        current_low_freq_prediction = args.low_freq_prediction
                    else:
                        current_high_freq_target = args.high_freq_target
                        current_high_freq_prediction = args.high_freq_prediction
                        current_low_freq_target = args.low_freq_target
                        current_low_freq_prediction = args.low_freq_prediction
                
                if args.latent_fusion:
                    # ====================================================================
                    # LATENT-SPACE FUSION (NEW - 2-3x speedup)
                    # Build pyramids in latent space (4x32x32), no VAE decode/encode!
                    # ====================================================================
                    
                    # Build prediction pyramid in latent space
                    prediction_pyramid = build_laplacian_pyramid_latent(xt, levels=args.pyramid_levels)
                    
                    # Fuse pyramids in latent space with adaptive weights
                    if args.use_level_weights:
                        fused_pyramid = []
                        for level in range(args.pyramid_levels):
                            if level < args.pyramid_levels - 1:
                                # High-frequency: anonymization focus (with decay)
                                if args.no_target_fusion:
                                    # 2-way fusion: synthetic + prediction only
                                    fused_level = (current_high_freq_synthetic * synthetic_pyramid[level] + 
                                                  current_high_freq_prediction * prediction_pyramid[level])
                                else:
                                    # 3-way fusion: target + synthetic + prediction
                                    fused_level = (current_high_freq_target * target_pyramid[level] + 
                                                  current_high_freq_synthetic * synthetic_pyramid[level] + 
                                                  current_high_freq_prediction * prediction_pyramid[level])
                            else:
                                # Low-frequency: demographic preservation (with decay)
                                if args.no_target_fusion:
                                    # 2-way fusion: synthetic + prediction only
                                    fused_level = (current_low_freq_synthetic * synthetic_pyramid[level] + 
                                                  current_low_freq_prediction * prediction_pyramid[level])
                                else:
                                    # 3-way fusion: target + synthetic + prediction
                                    fused_level = (current_low_freq_target * target_pyramid[level] + 
                                              current_low_freq_synthetic * synthetic_pyramid[level] + 
                                              current_low_freq_prediction * prediction_pyramid[level])
                            fused_pyramid.append(fused_level)
                    else:
                        # Uniform weights
                        fused_pyramid = []
                        for level in range(args.pyramid_levels):
                            if args.no_target_fusion:
                                # 2-way fusion
                                fused_level = (args.w_synthetic * synthetic_pyramid[level] + 
                                              args.w_prediction * prediction_pyramid[level])
                            else:
                                # 3-way fusion
                                fused_level = (args.w_target * target_pyramid[level] + 
                                              args.w_synthetic * synthetic_pyramid[level] + 
                                              args.w_prediction * prediction_pyramid[level])
                            fused_pyramid.append(fused_level)
                    
                    # Reconstruct latent from fused pyramid (no VAE operations!)
                    xt = reconstruct_from_pyramid(fused_pyramid)
                    
                else:
                    # ====================================================================
                    # IMAGE-SPACE FUSION (ORIGINAL - slower but higher quality)
                    # Requires VAE decode + encode at each fusion step
                    # ====================================================================
                    
                    # STEP 3: Decode current latent to image space
                    with torch.no_grad():
                        current_img = vae.decode(xt / scale_factor)
                        current_img = torch.clamp(current_img, -1, 1)
                    
                    # STEP 4: Compute Laplacian pyramid of the current prediction
                    prediction_pyramid = build_laplacian_pyramid(current_img, levels=args.pyramid_levels)
                    
                    # STEP 5: Fuse bands at each pyramid level
                    if args.use_level_weights:
                        # Level-dependent fusion: different weights for high/low frequency
                        fused_img = fuse_pyramids(
                            target_pyramid=target_pyramid,
                            synthetic_pyramid=synthetic_pyramid,
                            prediction_pyramid=prediction_pyramid,
                            use_level_weights=True,
                            high_freq_weights=(args.high_freq_target, args.high_freq_synthetic, args.high_freq_prediction),
                            low_freq_weights=(args.low_freq_target, args.low_freq_synthetic, args.low_freq_prediction)
                        )
                    else:
                        # Uniform fusion: same weights for all levels
                        fused_img = fuse_pyramids(
                            target_pyramid=target_pyramid,
                            synthetic_pyramid=synthetic_pyramid,
                            prediction_pyramid=prediction_pyramid,
                            w_target=args.w_target,
                            w_synthetic=args.w_synthetic,
                            w_prediction=args.w_prediction
                        )
                    
                    # STEP 6: Encode fused image back to latent
                    with torch.no_grad():
                        vae_output = vae.encode(fused_img)
                        if isinstance(vae_output, tuple):
                            xt = vae_output[0] * scale_factor
                        else:
                            xt = vae_output * scale_factor
                
                # ========================================================================
                # VISUALIZATION: Save intermediate fusion results for first batch
                # ========================================================================
                if batch_idx == 0 and i in [499, 400, 300, 200, 100, 50, 0]:  # Save at key timesteps
                    vis_save_dir = os.path.join(Save_monitoring_path, 'visualization_samples', 'fusion_process')
                    os.makedirs(vis_save_dir, exist_ok=True)
                    
                    for img_idx in range(min(4, len(batch_img_names))):  # Save first 4 images
                        img_name = os.path.basename(batch_img_names[img_idx])
                        
                        # Decode latent for visualization (whether using latent or image fusion)
                        with torch.no_grad():
                            if args.latent_fusion:
                                # Decode current latent (before fusion pyramid was built)
                                current_img = vae.decode(xt / scale_factor)
                                current_img = torch.clamp(current_img, -1, 1)
                                # Decode fused latent
                                fused_img_vis = current_img  # In latent fusion, xt is already fused
                            else:
                                # Already have decoded images from image-space fusion
                                fused_img_vis = fused_img
                        
                        # Current prediction (before fusion)
                        if not args.latent_fusion:
                            pred_vis = (current_img[img_idx].cpu() + 1) / 2
                            pred_vis = torch.clamp(pred_vis * 255, 0, 255).to(torch.uint8)
                            torchvision.transforms.ToPILImage()(pred_vis).save(
                                os.path.join(vis_save_dir, f'{img_idx:02d}_step{i:03d}_e_prediction.png')
                            )
                        
                        # Fused image (after fusion)
                        fused_vis = (fused_img_vis[img_idx].cpu() + 1) / 2
                        fused_vis = torch.clamp(fused_vis * 255, 0, 255).to(torch.uint8)
                        torchvision.transforms.ToPILImage()(fused_vis).save(
                            os.path.join(vis_save_dir, f'{img_idx:02d}_step{i:03d}_f_fused.png')
                        )
                        
                        # Save prediction pyramid levels (first image only, to reduce file count)
                        # Skip for latent fusion (pyramids are in latent space, not interpretable as images)
                        if img_idx == 0 and not args.latent_fusion:
                            for level_idx in range(args.pyramid_levels):
                                pred_pyr = prediction_pyramid[level_idx][img_idx].cpu()
                                pred_pyr_vis = (pred_pyr - pred_pyr.min()) / (pred_pyr.max() - pred_pyr.min() + 1e-8)
                                pred_pyr_vis = torch.clamp(pred_pyr_vis * 255, 0, 255).to(torch.uint8)
                                torchvision.transforms.ToPILImage()(pred_pyr_vis).save(
                                    os.path.join(vis_save_dir, f'{img_idx:02d}_step{i:03d}_g_pred_pyramid_level{level_idx}.png')
                                )
                    
                    if i == 499:  # Print only once
                        print(f"\n📸 Saving fusion process visualizations at timesteps: [499, 400, 300, 200, 100, 50, 0]")
                        print(f"   Location: {vis_save_dir}\n")
                # ========================================================================
            # If not applying fusion, xt remains as-is from scheduler step

            # Diagnostic only: record BEFORE and AFTER states at EVERY reverse step.
            # These decodes do not feed back into the model or consume random numbers.
            if inspect_this_batch:
                t_index = int(i)
                pre_path = trajectory_dir / f'step_{step_idx:03d}_t{t_index:03d}_before.png'
                post_path = trajectory_dir / f'step_{step_idx:03d}_t{t_index:03d}_after.png'
                _save_trajectory_frame(pre_fusion_latent, pre_path, vae, scale_factor)
                _save_trajectory_frame(xt[:1], post_path, vae, scale_factor)
                after_latent = xt[:1].detach()
                delta = (after_latent - pre_fusion_latent).float()
                synthetic_active = bool(apply_fusion and (
                    args.stop_synthetic_at_step is None or t_index >= args.stop_synthetic_at_step
                ))
                trajectory_steps.append(t_index)
                trajectory_rows.append({
                    'iteration': step_idx,
                    'timestep': t_index,
                    'fusion_scheduled': int(bool(apply_fusion)),
                    'synthetic_active_by_cutoff': int(synthetic_active),
                    'pre_mean': float(pre_fusion_latent.float().mean().item()),
                    'pre_std': float(pre_fusion_latent.float().std().item()),
                    'post_mean': float(after_latent.float().mean().item()),
                    'post_std': float(after_latent.float().std().item()),
                    'fusion_delta_rms': float(delta.square().mean().sqrt().item()),
                    'unet_noise_pred_std': float(noise_pred[:1].detach().float().std().item()),
                    'scheduler_x0_estimate_std': float(x0_pred[:1].detach().float().std().item()),
                })

            if i == 0:
                all_latents.append(xt.cpu())
                all_prompts.extend(txt_original)
                all_image_names.extend(batch_img_names)
                
                # ============================================================================
                # FINAL COMPARISON: Create side-by-side comparison grid for first batch
                # ============================================================================
                if batch_idx == 0:
                    vis_save_dir = os.path.join(Save_monitoring_path, 'visualization_samples')
                    
                    print(f"\n{'='*80}")
                    print(f"🎨 CREATING FINAL COMPARISON GRID")
                    print(f"{'='*80}")
                    
                    # Decode final latent for visualization
                    with torch.no_grad():
                        final_images = vae.decode(xt / scale_factor)
                        final_images = torch.clamp(final_images, -1, 1)
                    
                    comparison_images = []
                    for img_idx in range(min(4, len(batch_img_names))):
                        img_name = batch_img_names[img_idx]
                        prompt = txt_original[img_idx]
                        class_key = clean_prompt(prompt, wrap=False)
                        
                        # Original
                        orig = (im_for_vae[img_idx].cpu() + 1) / 2
                        orig = torch.clamp(orig, 0, 1)
                        
                        # Synthetic prototype (handle both rotation and averaging modes)
                        if class_key in prototype_library:
                            if args.rotate_prototypes:
                                # Show the prototype used for this image
                                _, selected_k, _ = batch_prototype_indices[img_idx]
                                synth = (prototype_library[class_key]['images'][selected_k][0].cpu() + 1) / 2
                            else:
                                synth = (prototype_library[class_key]['image'][0].cpu() + 1) / 2
                            synth = torch.clamp(synth, 0, 1)
                        else:
                            synth = torch.zeros_like(orig)
                        
                        # Final anonymized
                        anon = (final_images[img_idx].cpu() + 1) / 2
                        anon = torch.clamp(anon, 0, 1)
                        
                        # Stack horizontally: [Original | Synthetic | Anonymized]
                        comparison = torch.cat([orig, synth, anon], dim=2)
                        comparison_images.append(comparison)
                    
                    # Create grid: rows = images, columns = [Original | Synthetic | Anonymized]
                    comparison_grid = torch.stack(comparison_images, dim=0)
                    comparison_grid = (comparison_grid * 255).to(torch.uint8)
                    
                    # Save individual rows
                    for img_idx, comp in enumerate(comparison_grid):
                        torchvision.transforms.ToPILImage()(comp).save(
                            os.path.join(vis_save_dir, f'{img_idx:02d}_z_comparison_Original_Synthetic_Anonymized.png')
                        )
                    
                    # Save full grid
                    full_grid = make_grid(comparison_grid, nrow=1, padding=10, pad_value=255)
                    torchvision.transforms.ToPILImage()(full_grid).save(
                        os.path.join(vis_save_dir, 'FINAL_COMPARISON_GRID.png')
                    )
                    
                    print(f"  ✓ Saved comparison grid: FINAL_COMPARISON_GRID.png")
                    print(f"  ✓ Layout: [Original | Synthetic Prototype | Anonymized Result]")
                    print(f"  ✓ Total samples visualized: {len(comparison_images)}")
                    print(f"{'='*80}\n")
                # ============================================================================
                                
                ims = vae.decode(xt.float() / scale_factor)
            else:
                ims = xt

            if not os.path.exists(os.path.join(dataset_name, f'samples_img_txt_{time_steps}')):
                if not os.path.exists(dataset_name): 
                    os.makedirs(dataset_name, exist_ok=True)
                os.makedirs(os.path.join(dataset_name, f'samples_img_txt_{time_steps}'), exist_ok=True)
            
            if i % 50 == 0:
                
                ims = torch.clamp(ims, -1., 1.).detach().cpu()
                ims = (ims + 1) / 2
                ims = ims * 255
                ims = ims.to(torch.uint8)            
                grid = make_grid(ims, nrow=8)
                if batch_idx==1:
                    img = torchvision.transforms.ToPILImage()(ims[1])
                    img.save(os.path.join(dataset_name, f'samples_img_txt_{time_steps}', 'x0_{}.png'.format(i)))
                if i == 0:
                    for b, img_name in enumerate(batch_img_names):
                        single_img = torchvision.transforms.ToPILImage()(ims[b])
                        original_name = img_name
                        new_name = os.path.splitext(original_name)[0] + "_gen"
                        person_id = os.path.splitext(os.path.basename(original_name))[0].split('_')[0]
                        person_folder = os.path.join(Save_monitoring_path, 'Generated_images', person_id)
                        os.makedirs(person_folder, exist_ok=True)
                        single_img.save(os.path.join(person_folder, f'{new_name}_{i}.png'))
                        single_img.save(os.path.join(Save_monitoring_path, f'{new_name}_{i}.png'))
                        single_img.close()

            denoise_time += timed_block_end(denoise_start)

        if inspect_this_batch:
            log_file = trajectory_dir / 'trajectory_metrics.csv'
            with open(log_file, 'w', newline='', encoding='utf-8') as fp:
                writer = csv.DictWriter(fp, fieldnames=list(trajectory_rows[0].keys()))
                writer.writeheader()
                writer.writerows(trajectory_rows)
            _write_trajectory_overview(trajectory_dir, trajectory_steps)
            print(f'[TRAJECTORY] Saved {len(trajectory_rows)} before/after frame pairs, '
                  f'{log_file.name}, and trajectory_overview.png')

        save_start = timed_block_start()
        latents_save_path = os.path.join(Save_monitoring_path, 'all_latents_with_meta.pt')
        torch.save({
            "latents": torch.cat(all_latents, dim=0),
            "prompts": all_prompts,
            "image_names": all_image_names
        }, latents_save_path)
        save_time += timed_block_end(save_start)

        batch_total_time = timed_block_end(batch_wall_start)
        print(
            f"\n[TIMING] Batch {batch_idx + 1}: "
            f"setup={setup_time:.2f}s | prototype={prototype_time:.2f}s | "
            f"clip={clip_time:.2f}s | denoise={denoise_time:.2f}s | "
            f"save+cleanup={save_time:.2f}s | total={batch_total_time:.2f}s"
        )
    
    data = torch.load(latents_save_path)
    print(data['latents'].shape)
    print(data['prompts'][0])
    print(data['image_names'][0])

random.seed(args.experiment_seed)
np.random.seed(args.experiment_seed)
torch.manual_seed(args.experiment_seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.experiment_seed)

# Configure SCS once, outside the denoising loop
if args.scs_masking == "no_scs":
    scs_mode = "full"
elif args.scs_masking in ("strong", "moderate", "mild"):
    scs_mode = args.scs_mode
else:
    raise ValueError(f"Unknown SCS masking: {args.scs_masking}")
with torch.no_grad():
        sample_with_img(model, scheduler, vae, args.text_weight)
