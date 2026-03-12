#!/usr/bin/env python3
"""
Setup reference audio files for test set evaluation.

This script reads a dataset config YAML file and copies the original audio files
to the test-features cache directory for evaluation metrics computation.
"""

import argparse
import pandas as pd
import shutil
import yaml
from pathlib import Path
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger()


def load_dataset_config(config_path: Path) -> dict:
    """Load dataset configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_reference_audio(
    dataset_config_path: str,
    split: str = 'test',
    force: bool = False
):
    """
    Setup reference audio files for a dataset split.
    
    Args:
        dataset_config_path: Path to dataset config YAML
        split: Dataset split to process (default: test)
        force: Force re-copy even if files exist
    """
    config_path = Path(dataset_config_path)
    if not config_path.exists():
        log.error(f"Config file not found: {config_path}")
        return
    
    log.info(f"Loading dataset config from {config_path}")
    config = load_dataset_config(config_path)
    
    # Get paths from config
    dataset_name = config['name']
    audio_root = Path(config['audio_path'])
    
    # Get split-specific config
    if split not in config['splits']:
        log.error(f"Split '{split}' not found in config")
        return
    
    split_config = config['splits'][split]
    eval_gt_cache = split_config.get('eval_gt_cache')
    
    if not eval_gt_cache:
        log.warning(f"No eval_gt_cache specified for {split} split")
        return
    
    cache_dir = Path(eval_gt_cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Get TSV path
    tsv_template = config.get('tsv_template')
    if tsv_template:
        tsv_path = Path(tsv_template.format(split=split))
    else:
        log.error("No tsv_template found in config")
        return
    
    if not tsv_path.exists():
        log.error(f"TSV file not found: {tsv_path}")
        return
    
    # Load TSV to get sample IDs and paths
    log.info(f"Loading {split} samples from {tsv_path}")
    df = pd.read_csv(tsv_path, sep='\t', dtype={'id': str})
    log.info(f"Loaded {len(df)} samples")
    
    # Check if TSV has path column
    if 'path' not in df.columns:
        # Try to load from full TSV
        full_tsv_path = tsv_path.parent / tsv_path.name.replace('-memmap.tsv', '-full.tsv')
        if full_tsv_path.exists():
            log.info(f"Loading paths from {full_tsv_path}")
            df_full = pd.read_csv(full_tsv_path, sep='\t', dtype={'id': str})
            if 'path' in df_full.columns:
                df = df.merge(df_full[['id', 'path']], on='id', how='left')
            else:
                log.error(f"No 'path' column found in {full_tsv_path}")
                return
        else:
            log.error(f"No 'path' column in TSV and full TSV not found: {full_tsv_path}")
            return
    
    # Process each sample
    copied_count = 0
    skipped_count = 0
    missing_count = 0
    
    log.info(f"Copying reference audio files to {cache_dir}")
    for idx, row in tqdm(df.iterrows(), total=len(df), desc='Processing'):
        sample_id = row['id']
        dest_file = cache_dir / f'{sample_id}.wav'
        
        # Skip if already exists and not forcing
        if dest_file.exists() and not force:
            skipped_count += 1
            continue
        
        # Get source audio path
        if pd.isna(row.get('path')):
            missing_count += 1
            if missing_count <= 5:
                log.warning(f"No path found for sample {sample_id}")
            continue
        
        audio_rel_path = row['path']
        source_file = audio_root / audio_rel_path
        
        if not source_file.exists():
            missing_count += 1
            if missing_count <= 5:
                log.warning(f"Audio file not found: {source_file}")
            continue
        
        try:
            # Copy audio file to cache
            shutil.copy2(source_file, dest_file)
            copied_count += 1
        except Exception as e:
            log.error(f"Error copying {source_file} to {dest_file}: {e}")
            missing_count += 1
    
    # Summary
    log.info(f"\n{'='*60}")
    log.info(f"Reference audio setup complete!")
    log.info(f"{'='*60}")
    log.info(f"Dataset: {dataset_name}")
    log.info(f"Split: {split}")
    log.info(f"Copied: {copied_count} files")
    log.info(f"Skipped (already exist): {skipped_count} files")
    log.info(f"Missing: {missing_count} files")
    log.info(f"Cache directory: {cache_dir}")
    log.info(f"{'='*60}")
    
    if missing_count > 0:
        log.warning(f"\n{missing_count} audio files could not be found or copied.")
        log.warning(f"This might affect evaluation metrics that require reference audio.")


def main():
    parser = argparse.ArgumentParser(
        description='Setup reference audio for test set evaluation'
    )
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to dataset config YAML file'
    )
    parser.add_argument(
        '--split',
        type=str,
        default='test',
        help='Dataset split to process (default: test)'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force re-copy even if files already exist'
    )
    
    args = parser.parse_args()
    
    setup_reference_audio(
        dataset_config_path=args.config,
        split=args.split,
        force=args.force
    )


if __name__ == '__main__':
    main()
