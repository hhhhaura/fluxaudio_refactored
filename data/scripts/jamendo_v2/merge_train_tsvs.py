#!/usr/bin/env python3
"""
Merge train TSV files from parallel CLAP filtering.
"""

import argparse
import logging
from pathlib import Path
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger()


def merge_train_tsvs(
    data_dir: str,
    total_processes: int
):
    """Merge train-memmap-*.tsv and train-full-*.tsv files."""
    
    data_dir = Path(data_dir)
    
    log.info("="*60)
    log.info("Merging Train TSV Files")
    log.info("="*60)
    
    # Merge train-memmap files
    log.info("\nMerging train-memmap files...")
    memmap_dfs = []
    for i in range(total_processes):
        tsv_path = data_dir / f'train-memmap-{i}.tsv'
        if tsv_path.exists():
            df = pd.read_csv(tsv_path, sep='\t')
            memmap_dfs.append(df)
            log.info(f"  Loaded {tsv_path}: {len(df)} samples")
        else:
            log.warning(f"  Missing: {tsv_path}")
    
    if memmap_dfs:
        merged_memmap = pd.concat(memmap_dfs, ignore_index=True)
        output_memmap = data_dir / 'train-memmap.tsv'
        merged_memmap.to_csv(output_memmap, sep='\t', index=False)
        log.info(f"\nMerged train-memmap.tsv: {len(merged_memmap)} samples")
    else:
        log.error("No train-memmap files found!")
        return
    
    # Merge train-full files
    log.info("\nMerging train-full files...")
    full_dfs = []
    for i in range(total_processes):
        tsv_path = data_dir / f'train-full-{i}.tsv'
        if tsv_path.exists():
            df = pd.read_csv(tsv_path, sep='\t')
            full_dfs.append(df)
            log.info(f"  Loaded {tsv_path}: {len(df)} samples")
        else:
            log.warning(f"  Missing: {tsv_path}")
    
    if full_dfs:
        merged_full = pd.concat(full_dfs, ignore_index=True)
        output_full = data_dir / 'train-full.tsv'
        merged_full.to_csv(output_full, sep='\t', index=False)
        log.info(f"\nMerged train-full.tsv: {len(merged_full)} samples")
    else:
        log.error("No train-full files found!")
        return
    
    # Print statistics
    log.info("\n" + "="*60)
    log.info("Merge Statistics:")
    log.info("="*60)
    log.info(f"Total train samples: {len(merged_memmap)}")
    if 'bucket' in merged_memmap.columns:
        bucket_1 = len(merged_memmap[merged_memmap['bucket'] == 1])
        bucket_0 = len(merged_memmap[merged_memmap['bucket'] == 0])
        log.info(f"  Bucket 1 (CLAP>0.33): {bucket_1}")
        log.info(f"  Bucket 0 (0.2<CLAP<0.33): {bucket_0}")
    
    log.info("\n" + "="*60)
    log.info("Merge completed!")
    log.info("="*60)
    log.info(f"\nOutput files:")
    log.info(f"  {output_memmap}")
    log.info(f"  {output_full}")
    
    # Optionally clean up individual files
    cleanup = input("\nDelete individual process TSV files? (y/n): ")
    if cleanup.lower() == 'y':
        for i in range(total_processes):
            memmap_path = data_dir / f'train-memmap-{i}.tsv'
            full_path = data_dir / f'train-full-{i}.tsv'
            if memmap_path.exists():
                memmap_path.unlink()
                log.info(f"  Deleted {memmap_path}")
            if full_path.exists():
                full_path.unlink()
                log.info(f"  Deleted {full_path}")
        log.info("Cleanup completed!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Merge train TSV files')
    parser.add_argument('--data_dir', type=str,
                       default='/home/hhhhaura/dmir_lab/ICME26-ATTM/v2/data/jamendo_v2')
    parser.add_argument('--total_processes', type=int, default=2,
                       help='Total number of processes used in CLAP filtering')
    
    args = parser.parse_args()
    
    merge_train_tsvs(
        data_dir=args.data_dir,
        total_processes=args.total_processes
    )
