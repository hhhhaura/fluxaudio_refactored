#!/usr/bin/env python3
"""Replace bucket column in train-memmap.tsv with normalized CLAP scores."""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

def normalize_clap_scores(full_tsv_path, memmap_tsv_path, output_path=None):
    """
    Replace bucket column with normalized CLAP scores.
    
    Args:
        full_tsv_path: Path to train-full.tsv (contains clap_score)
        memmap_tsv_path: Path to train-memmap.tsv (contains bucket)
        output_path: Optional output path (defaults to overwriting memmap_tsv_path)
    """
    print(f"Loading full TSV: {full_tsv_path}")
    df_full = pd.read_csv(full_tsv_path, sep='\t', dtype={'id': str}, low_memory=False, on_bad_lines='skip')
    print(f"  Rows: {len(df_full)}")
    
    print(f"\nLoading memmap TSV: {memmap_tsv_path}")
    df_memmap = pd.read_csv(memmap_tsv_path, sep='\t', dtype={'id': str}, on_bad_lines='skip')
    print(f"  Rows: {len(df_memmap)}")
    
    # Extract CLAP scores from full TSV
    print("\nComputing normalized CLAP scores...")
    # Convert to float to handle Arrow string arrays
    clap_scores = pd.to_numeric(df_full['clap_score'], errors='coerce').values
    
    # Remove NaN values if any
    clap_scores = clap_scores[~np.isnan(clap_scores)]
    
    # Compute statistics
    min_score = clap_scores.min()
    max_score = clap_scores.max()
    mean_score = clap_scores.mean()
    std_score = clap_scores.std()
    p75_score = np.percentile(clap_scores, 75)
    
    print(f"  CLAP score statistics:")
    print(f"    Min:  {min_score:.6f}")
    print(f"    Max:  {max_score:.6f}")
    print(f"    Mean: {mean_score:.6f}")
    print(f"    Std:  {std_score:.6f}")
    print(f"    75th percentile: {p75_score:.6f}")
    
    # Normalize so that min = 0.0 and 75th percentile = 1.0
    # Formula: (score - min) / (p75 - min), then cap at 1.0
    normalized_scores = (clap_scores - min_score) / (p75_score - min_score)
    normalized_scores = np.minimum(normalized_scores, 1.0)  # Cap at 1.0
    
    print(f"\n  Normalized CLAP score statistics:")
    print(f"    Min:  {normalized_scores.min():.6f}")
    print(f"    Max:  {normalized_scores.max():.6f}")
    print(f"    Mean: {normalized_scores.mean():.6f}")
    print(f"    Std:  {normalized_scores.std():.6f}")
    
    # Create mapping from ID to normalized CLAP score
    id_to_normalized_clap = dict(zip(df_full['id'], normalized_scores))
    
    # Replace bucket column with normalized CLAP scores and rename to norm_clap
    print("\nReplacing bucket column with normalized CLAP scores...")
    
    # If bucket column exists, rename it to norm_clap, otherwise create norm_clap
    if 'bucket' in df_memmap.columns:
        df_memmap = df_memmap.rename(columns={'bucket': 'norm_clap'})
    
    df_memmap['norm_clap'] = df_memmap['id'].map(id_to_normalized_clap)
    
    # Check for missing values
    missing_count = df_memmap['norm_clap'].isna().sum()
    if missing_count > 0:
        print(f"  WARNING: {missing_count} rows have missing CLAP scores")
        print(f"  These IDs are in memmap but not in full TSV")
        # Fill missing with mean
        norm_mean = normalized_scores.mean()
        df_memmap['norm_clap'] = df_memmap['norm_clap'].fillna(norm_mean)
        print(f"  Filled missing values with mean: {norm_mean:.6f}")
    
    # Save output
    if output_path is None:
        output_path = memmap_tsv_path
    
    print(f"\nSaving to: {output_path}")
    df_memmap.to_csv(output_path, sep='\t', index=False)
    print(f"✅ Done!")
    
    # Show sample
    print("\nSample of updated data:")
    print(df_memmap[['id', 'norm_clap']].head(10))
    
    return df_memmap

if __name__ == "__main__":
    data_dir = Path("/home/hhhhaura/dmir_lab/ICME26-ATTM/v2/data/jamendo_v2")
    
    full_tsv = data_dir / "train-full.tsv"
    memmap_tsv = data_dir / "train-memmap.tsv"
    
    if not full_tsv.exists():
        print(f"Error: Full TSV not found: {full_tsv}")
        sys.exit(1)
    
    if not memmap_tsv.exists():
        print(f"Error: Memmap TSV not found: {memmap_tsv}")
        sys.exit(1)
    
    # Create backup
    backup_path = data_dir / "train-memmap_backup_before_clap.tsv"
    print(f"Creating backup: {backup_path}")
    import shutil
    shutil.copy(memmap_tsv, backup_path)
    
    normalize_clap_scores(full_tsv, memmap_tsv)
