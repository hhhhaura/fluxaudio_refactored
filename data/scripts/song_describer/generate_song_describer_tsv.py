#!/usr/bin/env python3
"""
Generate TSV files for song_describer dataset that match the NPZ files.
Each NPZ file gets its own TSV entry with the same caption as the original.
"""

import argparse
import logging
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import glob

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger()


def generate_tsv_for_split(original_tsv: Path, npz_dir: Path, output_tsv: Path):
    """
    Generate a new TSV file where each NPZ file has a corresponding entry.
    
    Args:
        original_tsv: Original TSV with base entries (e.g., train-memmap.tsv)
        npz_dir: Directory containing NPZ files
        output_tsv: Output TSV path
    """
    # Load original TSV
    df_original = pd.read_csv(original_tsv, sep='\t')
    log.info(f"Loaded {len(df_original)} entries from {original_tsv}")
    
    # Create a mapping of base_id -> caption
    caption_map = {}
    for _, row in df_original.iterrows():
        caption_map[str(row['id'])] = row['caption']
    
    # Find all NPZ files
    npz_files = sorted(glob.glob(f"{npz_dir}/*.npz"))
    log.info(f"Found {len(npz_files)} NPZ files in {npz_dir}")
    
    # Create new entries
    new_entries = []
    missing_captions = set()
    
    for npz_file in tqdm(npz_files, desc="Processing NPZ files"):
        # Extract ID from filename (e.g., "773_0_5.npz" -> "773_0_5")
        npz_id = Path(npz_file).stem
        
        # The base_id is the original ID (e.g., "773_0_5" -> "773_0")
        # NPZ files are named as {original_id}_{clip_idx}.npz
        parts = npz_id.rsplit('_', 1)
        if len(parts) == 2:
            base_id = parts[0]
            clip_idx = parts[1]
        else:
            log.warning(f"Unexpected NPZ filename format: {npz_file}")
            continue
        
        # Get caption from original TSV
        if base_id in caption_map:
            caption = caption_map[base_id]
            new_entries.append({
                'id': npz_id,
                'caption': caption
            })
        else:
            missing_captions.add(base_id)
    
    if missing_captions:
        log.warning(f"Missing captions for {len(missing_captions)} base IDs")
        log.warning(f"Examples: {list(missing_captions)[:5]}")
    
    # Create new DataFrame
    df_new = pd.DataFrame(new_entries)
    log.info(f"Created {len(df_new)} entries for new TSV")
    
    # Save to file
    output_tsv.parent.mkdir(parents=True, exist_ok=True)
    df_new.to_csv(output_tsv, sep='\t', index=False)
    log.info(f"Saved new TSV to {output_tsv}")
    
    return df_new


def main():
    parser = argparse.ArgumentParser(description='Generate TSV files for song_describer dataset')
    parser.add_argument('--data_dir', type=str, default='data/song_describer',
                       help='Data directory containing TSV and NPZ files')
    
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    
    # Process each split
    for split in ['train', 'val', 'test']:
        log.info(f"\n{'='*60}")
        log.info(f"Processing {split} split")
        log.info(f"{'='*60}")
        
        original_tsv = data_dir / f"{split}-memmap.tsv"
        npz_dir = data_dir / f"{split}-npz-t5-clap"
        output_tsv = data_dir / f"{split}-memmap-expanded.tsv"
        
        if not original_tsv.exists():
            log.warning(f"Original TSV not found: {original_tsv}, skipping")
            continue
        
        if not npz_dir.exists():
            log.warning(f"NPZ directory not found: {npz_dir}, skipping")
            continue
        
        df = generate_tsv_for_split(original_tsv, npz_dir, output_tsv)
        log.info(f"✓ Generated {output_tsv} with {len(df)} entries\n")
    
    log.info("\n" + "="*60)
    log.info("Done! Update your dataset config to use the new TSV files:")
    log.info("  tsv_template: data/song_describer/{split}-memmap-expanded.tsv")
    log.info("="*60)


if __name__ == '__main__':
    main()
