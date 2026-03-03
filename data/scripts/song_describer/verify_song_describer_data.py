#!/usr/bin/env python3
"""
Verify Song Describer dataset processing.
Quick script to check if NPZ files have correct shapes and data.
"""

import argparse
import numpy as np
from pathlib import Path
import pandas as pd

def verify_npz_file(npz_path: Path):
    """Verify a single NPZ file."""
    try:
        data = np.load(npz_path)
        
        required_keys = ['mean', 'std', 'seq_cond', 'glob_cond']
        for key in required_keys:
            if key not in data:
                return False, f"Missing key: {key}"
        
        # Check shapes
        expected_shapes = {
            'mean': (312, 20),
            'std': (312, 20),
            'seq_cond': (77, 1024),
            'glob_cond': (512,)
        }
        
        for key, expected_shape in expected_shapes.items():
            actual_shape = data[key].shape
            if actual_shape != expected_shape:
                return False, f"{key} shape mismatch: expected {expected_shape}, got {actual_shape}"
        
        return True, "OK"
    except Exception as e:
        return False, str(e)


def main():
    parser = argparse.ArgumentParser(description='Verify Song Describer dataset')
    parser.add_argument('--data_dir', type=str, default='data/song_describer',
                       help='Data directory')
    parser.add_argument('--split', type=str, default='train',
                       help='Split to verify (train/val/test)')
    parser.add_argument('--num_samples', type=int, default=5,
                       help='Number of samples to check')
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    
    print("="*60)
    print(f"Verifying Song Describer Dataset - {args.split} split")
    print("="*60)
    
    # Check TSV file
    tsv_path = data_dir / f'{args.split}-memmap.tsv'
    if not tsv_path.exists():
        print(f"❌ TSV file not found: {tsv_path}")
        return
    
    df = pd.read_csv(tsv_path, sep='\t')
    print(f"\n✓ TSV file found: {len(df)} entries")
    print(f"  Columns: {list(df.columns)}")
    
    # Check NPZ directory
    npz_dir = data_dir / f'{args.split}-npz-t5-clap'
    if not npz_dir.exists():
        print(f"❌ NPZ directory not found: {npz_dir}")
        return
    
    npz_files = list(npz_dir.glob('*.npz'))
    print(f"\n✓ NPZ directory found: {len(npz_files)} files")
    
    # Check a few NPZ files
    print(f"\nChecking {min(args.num_samples, len(npz_files))} NPZ files...")
    for i, npz_file in enumerate(npz_files[:args.num_samples]):
        success, msg = verify_npz_file(npz_file)
        status = "✓" if success else "❌"
        print(f"  {status} {npz_file.name}: {msg}")
    
    # Check latent statistics
    print("\nChecking latent statistics...")
    mean_path = data_dir / 'latent_mean.pt'
    std_path = data_dir / 'latent_std.pt'
    
    if mean_path.exists():
        print(f"  ✓ latent_mean.pt found")
    else:
        print(f"  ❌ latent_mean.pt not found")
    
    if std_path.exists():
        print(f"  ✓ latent_std.pt found")
    else:
        print(f"  ❌ latent_std.pt not found")
    
    # Check ground truth cache directories
    print("\nChecking ground truth cache directories...")
    for split in ['val', 'test']:
        gt_dir = data_dir / f'{split}-features'
        if gt_dir.exists():
            print(f"  ✓ {split}-features/ exists")
        else:
            print(f"  ⚠ {split}-features/ not found (needed for evaluation)")
    
    print("\n" + "="*60)
    print("Verification complete!")
    print("="*60)


if __name__ == '__main__':
    main()
