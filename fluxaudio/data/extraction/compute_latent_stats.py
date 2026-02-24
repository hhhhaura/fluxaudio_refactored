#!/usr/bin/env python3
"""
Compute latent mean and std from training data NPZ files.
This script computes the statistics needed for normalization during training.
"""

import argparse
import glob
import logging
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger()


def compute_latent_stats(npz_dir: str, output_dir: str = 'data/audiocaps'):
    """
    Compute mean and std of latent features from NPZ files.
    
    Args:
        npz_dir: Directory containing NPZ files with 'mean' and 'std' arrays
        output_dir: Directory to save the computed statistics
    """
    npz_dir = Path(npz_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all NPZ files
    npz_files = sorted(glob.glob(f"{npz_dir}/*.npz"))
    
    if not npz_files:
        raise ValueError(f"No NPZ files found in {npz_dir}")
    
    log.info(f"Found {len(npz_files)} NPZ files in {npz_dir}")
    
    # Load first file to get dimensions
    sample = np.load(npz_files[0])
    latent_seq_len, latent_dim = sample['mean'].shape
    log.info(f"Latent dimensions: seq_len={latent_seq_len}, dim={latent_dim}")
    
    # Accumulate statistics
    all_means = []
    all_stds = []
    
    log.info("Loading latent statistics from NPZ files...")
    for npz_file in tqdm(npz_files):
        data = np.load(npz_file)
        all_means.append(data['mean'])  # Shape: (seq_len, dim)
        all_stds.append(data['std'])    # Shape: (seq_len, dim)
    
    # Stack all samples: (num_samples, seq_len, dim)
    all_means = np.stack(all_means, axis=0)
    all_stds = np.stack(all_stds, axis=0)
    
    log.info(f"Stacked means shape: {all_means.shape}")
    log.info(f"Stacked stds shape: {all_stds.shape}")
    
    # Compute global mean and std across all samples and sequence positions
    # We want a single vector of shape (latent_dim,) for normalization
    # For sampled latents x = mean + std * noise:
    #   E[x] = E[mean]
    #   Var[x] = Var[mean] + E[std²]
    global_mean = all_means.mean(axis=(0, 1))  # Average over samples and sequence
    var_of_means = all_means.var(axis=(0, 1))  # Variance of the means
    mean_of_vars = (all_stds ** 2).mean(axis=(0, 1))  # Average posterior variance
    global_std = np.sqrt(var_of_means + mean_of_vars)  # Total std of sampled latents
    
    log.info(f"Global mean shape: {global_mean.shape}")
    log.info(f"Global std shape: {global_std.shape}")
    log.info(f"Global mean stats: min={global_mean.min():.4f}, max={global_mean.max():.4f}, mean={global_mean.mean():.4f}")
    log.info(f"Global std stats: min={global_std.min():.4f}, max={global_std.max():.4f}, mean={global_std.mean():.4f}")
    
    # Convert to torch tensors
    latent_mean = torch.from_numpy(global_mean).float()
    latent_std = torch.from_numpy(global_std).float()
    
    # Save to files
    mean_path = output_dir / 'latent_mean.pt'
    std_path = output_dir / 'latent_std.pt'
    
    torch.save(latent_mean, mean_path)
    torch.save(latent_std, std_path)
    
    log.info(f"Saved latent_mean to {mean_path}")
    log.info(f"Saved latent_std to {std_path}")
    
    return latent_mean, latent_std


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compute latent statistics from NPZ files')
    parser.add_argument('--npz_dir', type=str, default='data/audiocaps/train-npz-t5-clap',
                        help='Directory containing training NPZ files')
    parser.add_argument('--output_dir', type=str, default='data/audiocaps',
                        help='Directory to save computed statistics')
    
    args = parser.parse_args()
    
    compute_latent_stats(args.npz_dir, args.output_dir)
    log.info("Done!")
