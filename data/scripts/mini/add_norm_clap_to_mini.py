#!/usr/bin/env python3
"""Add norm_clap column to mini dataset TSV files for Beta Distribution testing."""

import pandas as pd
import numpy as np
from pathlib import Path

def add_norm_clap_column(tsv_path: Path, output_path: Path = None):
    """Add norm_clap column with random values in [0, 1] for testing."""
    if output_path is None:
        output_path = tsv_path
    
    print(f"Processing: {tsv_path}")
    
    # Read TSV
    df = pd.read_csv(tsv_path, sep='\t', dtype={'id': str})
    print(f"  Rows: {len(df)}")
    print(f"  Columns: {df.columns.tolist()}")
    
    # Check if norm_clap already exists
    if 'norm_clap' in df.columns:
        print(f"  ⚠️  norm_clap column already exists, skipping...")
        return df
    
    # Generate random normalized CLAP scores
    # Use a seed based on the split for reproducibility
    np.random.seed(42)
    
    # Generate scores with a realistic distribution
    # Beta distribution with alpha=2, beta=2 gives a bell curve centered at 0.5
    norm_clap_values = np.random.beta(2, 2, size=len(df))
    
    # Add column
    df['norm_clap'] = norm_clap_values
    
    # Save
    df.to_csv(output_path, sep='\t', index=False)
    print(f"  ✅ Added norm_clap column with mean={norm_clap_values.mean():.3f}, std={norm_clap_values.std():.3f}")
    print(f"  Saved to: {output_path}")
    
    return df

def main():
    mini_dir = Path("/home/hhhhaura/dmir_lab/ICME26-ATTM/v2/data/mini")
    
    splits = ['train', 'val', 'test']
    
    print("="*70)
    print("Adding norm_clap column to mini dataset TSV files")
    print("="*70)
    
    for split in splits:
        tsv_path = mini_dir / f"{split}-memmap.tsv"
        
        if not tsv_path.exists():
            print(f"\n⚠️  {split}-memmap.tsv not found, skipping...")
            continue
        
        print(f"\n{split.upper()} split:")
        add_norm_clap_column(tsv_path)
    
    print("\n" + "="*70)
    print("✅ Done! norm_clap column added to all mini dataset TSV files")
    print("="*70)

if __name__ == '__main__':
    main()
