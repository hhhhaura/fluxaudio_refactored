#!/usr/bin/env python3
"""
Compute latent statistics (mean and std) for the mini dataset.
This should be run after creating the mini dataset NPZ files.

Usage:
    python compute_latent_stats.py
"""

import argparse
import logging
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger()

# Default paths
MINI_DIR = Path("/home/hhhhaura/dmir_lab/ICME26-ATTM/v2/data/mini")


def compute_latent_statistics(npz_dir: Path, output_dir: Path):
    """
    Compute mean and std of VAE latents across the training set.
    
    Args:
        npz_dir: Directory containing NPZ files with 'mean' field
        output_dir: Directory to save latent_mean.pt and latent_std.pt
    """
    log.info(f"Computing latent statistics from {npz_dir}")
    
    # Find all NPZ files
    npz_files = sorted(npz_dir.glob("*.npz"))
    
    if len(npz_files) == 0:
        raise ValueError(f"No NPZ files found in {npz_dir}")
    
    log.info(f"Found {len(npz_files)} NPZ files")
    
    # First pass: collect all latent means to compute statistics
    all_latents = []
    
    for npz_file in tqdm(npz_files, desc="Loading latents"):
        try:
            data = np.load(npz_file)
            
            # Get latent mean (shape: [latent_seq_len, latent_dim])
            if 'mean' not in data:
                log.warning(f"'mean' not found in {npz_file.name}, skipping...")
                continue
            
            latent = data['mean']
            all_latents.append(latent)
            
        except Exception as e:
            log.error(f"Error loading {npz_file.name}: {e}")
            continue
    
    if len(all_latents) == 0:
        raise ValueError("No valid latents found!")
    
    log.info(f"Loaded {len(all_latents)} latent samples")
    
    # Stack all latents: [num_samples, latent_seq_len, latent_dim]
    all_latents = np.stack(all_latents, axis=0)
    log.info(f"Latent array shape: {all_latents.shape}")
    
    # Compute mean and std across samples and sequence length
    # Result shape: [latent_dim]
    latent_mean = all_latents.mean(axis=(0, 1))
    latent_std = all_latents.std(axis=(0, 1))
    
    log.info(f"Latent mean shape: {latent_mean.shape}")
    log.info(f"Latent std shape: {latent_std.shape}")
    log.info(f"Mean range: [{latent_mean.min():.4f}, {latent_mean.max():.4f}]")
    log.info(f"Std range: [{latent_std.min():.4f}, {latent_std.max():.4f}]")
    
    # Convert to torch tensors
    latent_mean_tensor = torch.from_numpy(latent_mean).float()
    latent_std_tensor = torch.from_numpy(latent_std).float()
    
    # Save to output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    mean_path = output_dir / "latent_mean.pt"
    std_path = output_dir / "latent_std.pt"
    
    torch.save(latent_mean_tensor, mean_path)
    torch.save(latent_std_tensor, std_path)
    
    log.info(f"Saved latent_mean.pt to {mean_path}")
    log.info(f"Saved latent_std.pt to {std_path}")
    
    return latent_mean_tensor, latent_std_tensor


def main():
    parser = argparse.ArgumentParser(description='Compute latent statistics for mini dataset')
    parser.add_argument('--npz_dir', type=str, 
                       default=str(MINI_DIR / 'train-npz-t5-clap'),
                       help='Directory containing training NPZ files')
    parser.add_argument('--output_dir', type=str,
                       default=str(MINI_DIR),
                       help='Output directory for latent statistics')
    
    args = parser.parse_args()
    
    npz_dir = Path(args.npz_dir)
    output_dir = Path(args.output_dir)
    
    log.info("="*70)
    log.info("Computing Latent Statistics for Mini Dataset")
    log.info("="*70)
    log.info(f"NPZ directory: {npz_dir}")
    log.info(f"Output directory: {output_dir}")
    
    if not npz_dir.exists():
        raise FileNotFoundError(f"NPZ directory not found: {npz_dir}")
    
    # Compute statistics
    latent_mean, latent_std = compute_latent_statistics(npz_dir, output_dir)
    
    log.info("\n" + "="*70)
    log.info("Latent Statistics Computed Successfully!")
    log.info("="*70)
    log.info(f"Files saved:")
    log.info(f"  - {output_dir / 'latent_mean.pt'}")
    log.info(f"  - {output_dir / 'latent_std.pt'}")
    log.info("\nThese files are now ready to be used in training configs.")


if __name__ == '__main__':
    main()
