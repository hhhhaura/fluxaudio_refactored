#!/usr/bin/env python3
"""
Merge optimized prompts from jamendo_mf_optimized.tsv and jamendo_qwen_optimized.tsv
into the opt_prompt column of all jamendo_v2 dataset TSV files.

The optimized prompt files have columns: path, caption
The dataset files have columns that may include: id, caption, bucket, clap_score, caption_type, base_id, path, segment_idx

This script will:
1. Load the optimized prompts indexed by path
2. For each dataset file, add/update the opt_prompt column based on the path field
3. Match using caption_type (mf or qwen) to select the appropriate optimized prompt
"""

import argparse
import logging
from pathlib import Path
import pandas as pd
from typing import Dict
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger()


def load_optimized_prompts(mf_tsv: Path, qwen_tsv: Path) -> tuple[Dict[str, str], Dict[str, str]]:
    """Load optimized prompts from MF and Qwen TSV files.
    
    Args:
        mf_tsv: Path to jamendo_mf_optimized.tsv
        qwen_tsv: Path to jamendo_qwen_optimized.tsv
    
    Returns:
        Tuple of (mf_prompts, qwen_prompts) where each is a dict mapping path -> caption
    """
    log.info(f"Loading MF optimized prompts from {mf_tsv}")
    df_mf = pd.read_csv(mf_tsv, sep='\t')
    mf_prompts = dict(zip(df_mf['path'], df_mf['caption']))
    log.info(f"Loaded {len(mf_prompts)} MF optimized prompts")
    
    log.info(f"Loading Qwen optimized prompts from {qwen_tsv}")
    df_qwen = pd.read_csv(qwen_tsv, sep='\t')
    qwen_prompts = dict(zip(df_qwen['path'], df_qwen['caption']))
    log.info(f"Loaded {len(qwen_prompts)} Qwen optimized prompts")
    
    return mf_prompts, qwen_prompts


def merge_prompts_into_file(
    tsv_path: Path,
    mf_prompts: Dict[str, str],
    qwen_prompts: Dict[str, str],
    id_to_path: Dict[str, str] = None,
    backup: bool = True
) -> None:
    """Merge optimized prompts into a dataset TSV file.
    
    Args:
        tsv_path: Path to the dataset TSV file to update
        mf_prompts: Dictionary mapping path -> MF optimized caption
        qwen_prompts: Dictionary mapping path -> Qwen optimized caption
        id_to_path: Dictionary mapping id -> path (for memmap files)
        backup: Whether to create a backup of the original file
    """
    log.info(f"\nProcessing {tsv_path}")
    
    # Check if this is a memmap file
    is_memmap = 'memmap' in tsv_path.name
    
    # Load the dataset file
    df = pd.read_csv(tsv_path, sep='\t', dtype={'id': str})
    log.info(f"Loaded {len(df)} rows")
    log.info(f"Columns: {df.columns.tolist()}")
    log.info(f"File type: {'memmap' if is_memmap else 'full'}")
    
    # Create backup only for non-memmap files
    if backup and not is_memmap:
        backup_path = tsv_path.with_suffix('.tsv.bak')
        df.to_csv(backup_path, sep='\t', index=False)
        log.info(f"Created backup at {backup_path}")
    elif is_memmap:
        log.info(f"Skipping backup for memmap file")
    
    # Check if we have the required columns
    has_path = 'path' in df.columns
    has_original_path = 'original_path' in df.columns
    has_id = 'id' in df.columns
    has_caption = 'caption' in df.columns
    
    if not has_id:
        log.warning(f"No 'id' column found in {tsv_path}, skipping...")
        return
    
    # For memmap files: replace caption column
    # For full files: add opt_prompt column
    if is_memmap:
        if not has_caption:
            log.warning(f"Memmap file missing 'caption' column in {tsv_path}, skipping...")
            return
        if not id_to_path:
            log.error(f"id_to_path mapping required for memmap files but not provided")
            return
        log.info(f"Will replace 'caption' column with optimized prompts")
    else:
        # Use original_path if available (matches optimized prompt paths), otherwise path
        if not has_original_path and not has_path:
            log.warning(f"No 'path' or 'original_path' column found in {tsv_path}, skipping...")
            return
        # Initialize opt_prompt column if it doesn't exist, or ensure it's string type
        if 'opt_prompt' not in df.columns:
            df['opt_prompt'] = None
        # Ensure opt_prompt column is object dtype to avoid pandas dtype errors
        df['opt_prompt'] = df['opt_prompt'].astype('object')
        log.info(f"Will add 'opt_prompt' column with optimized prompts")
        log.info(f"Using {'original_path' if has_original_path else 'path'} column for matching")
    
    # Merge optimized prompts using vectorized operations
    log.info("Extracting caption types and paths...")
    
    # Extract caption_type from id field
    df['caption_type_extracted'] = df['id'].astype(str).str.split('_').str[1]
    df['caption_type_extracted'] = df['caption_type_extracted'].where(
        df['caption_type_extracted'].isin(['mf', 'qwen']), None
    )
    
    # Get paths for lookup
    if is_memmap:
        # Map ids to paths
        df['lookup_path'] = df['id'].astype(str).map(id_to_path)
    else:
        # Use original_path if available, otherwise path
        if has_original_path:
            df['lookup_path'] = df['original_path'].fillna(df['path'])
        else:
            df['lookup_path'] = df['path']
    
    # Normalize paths (remove _instrumental/_vocals suffix)
    log.info("Normalizing paths...")
    def normalize_path(path):
        if pd.isna(path) or not path:
            return path
        path_obj = Path(str(path))
        if '_' in path_obj.stem:
            stem = path_obj.stem
            base_name = stem.split('_')[0]
            directory = path_obj.parent
            return str(directory / f"{base_name}.mp3")
        return path
    
    df['lookup_path'] = df['lookup_path'].apply(normalize_path)
    
    # Match optimized prompts
    log.info("Matching optimized prompts...")
    def get_optimized_prompt(row):
        path = row['lookup_path']
        caption_type = row['caption_type_extracted']
        
        if pd.isna(path):
            return None
        
        if caption_type == 'mf':
            opt_prompt = mf_prompts.get(path)
            if not opt_prompt:
                opt_prompt = qwen_prompts.get(path)
        elif caption_type == 'qwen':
            opt_prompt = qwen_prompts.get(path)
            if not opt_prompt:
                opt_prompt = mf_prompts.get(path)
        else:
            opt_prompt = qwen_prompts.get(path) or mf_prompts.get(path)
        
        return opt_prompt
    
    tqdm.pandas(desc=f"Processing {tsv_path.name}")
    matched_prompts = df.progress_apply(get_optimized_prompt, axis=1)
    
    # Update the dataframe
    if is_memmap:
        df['caption'] = matched_prompts.fillna(df['caption'])
    else:
        df['opt_prompt'] = matched_prompts
    
    # Clean up temporary columns
    df.drop(columns=['caption_type_extracted', 'lookup_path'], inplace=True)
    
    # Count matches
    matched = matched_prompts.notna().sum()
    unmatched = matched_prompts.isna().sum()
    
    # Save the updated file
    df.to_csv(tsv_path, sep='\t', index=False)
    log.info(f"Updated {tsv_path}")
    log.info(f"Matched: {matched}, Unmatched: {unmatched}")


def main():
    parser = argparse.ArgumentParser(
        description='Merge optimized prompts into jamendo_v2 dataset files'
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        default='/home/hhhhaura/dmir_lab/ICME26-ATTM/v2/data/jamendo_v2',
        help='Directory containing jamendo_v2 dataset files'
    )
    parser.add_argument(
        '--mf_optimized',
        type=str,
        default=None,
        help='Path to jamendo_mf_optimized.tsv (default: {data_dir}/jamendo_mf_optimized.tsv)'
    )
    parser.add_argument(
        '--qwen_optimized',
        type=str,
        default=None,
        help='Path to jamendo_qwen_optimized.tsv (default: {data_dir}/jamendo_qwen_optimized.tsv)'
    )
    parser.add_argument(
        '--files',
        nargs='+',
        default=[
            'train-full.tsv',
            'train-memmap.tsv',
            'val-full.tsv',
            'val-memmap.tsv',
            'test-full.tsv',
            'test-memmap.tsv'
        ],
        help='List of dataset files to update'
    )
    parser.add_argument(
        '--no-backup',
        action='store_true',
        help='Do not create backup files'
    )
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    
    # Set default paths for optimized prompt files
    mf_optimized = Path(args.mf_optimized) if args.mf_optimized else data_dir / 'jamendo_mf_optimized.tsv'
    qwen_optimized = Path(args.qwen_optimized) if args.qwen_optimized else data_dir / 'jamendo_qwen_optimized.tsv'
    
    # Check if optimized prompt files exist
    if not mf_optimized.exists():
        log.error(f"MF optimized prompts file not found: {mf_optimized}")
        return
    if not qwen_optimized.exists():
        log.error(f"Qwen optimized prompts file not found: {qwen_optimized}")
        return
    
    # Load optimized prompts
    mf_prompts, qwen_prompts = load_optimized_prompts(mf_optimized, qwen_optimized)
    
    # Build id_to_path mapping from full files for memmap processing
    log.info("\nBuilding id -> path mapping from full files...")
    id_to_path = {}
    for filename in args.files:
        if 'full' in filename:
            full_path = data_dir / filename
            if full_path.exists():
                df_full = pd.read_csv(full_path, sep='\t', dtype={'id': str})
                if 'id' in df_full.columns:
                    # Use original_path if available, otherwise path
                    path_col = 'original_path' if 'original_path' in df_full.columns else 'path'
                    if path_col in df_full.columns:
                        for _, row in tqdm(df_full.iterrows(), total=len(df_full), desc=f"Mapping {filename}", unit="rows"):
                            if pd.notna(row.get(path_col)):
                                id_to_path[str(row['id'])] = row[path_col]
    log.info(f"Built mapping for {len(id_to_path)} ids")
    
    # Process each dataset file
    log.info("\n" + "="*70)
    log.info("Merging optimized prompts into dataset files")
    log.info("="*70)
    
    for filename in args.files:
        tsv_path = data_dir / filename
        
        if not tsv_path.exists():
            log.warning(f"File not found: {tsv_path}, skipping...")
            continue
        
        merge_prompts_into_file(
            tsv_path,
            mf_prompts,
            qwen_prompts,
            id_to_path=id_to_path,
            backup=not args.no_backup
        )
    
    log.info("\n" + "="*70)
    log.info("Merge completed!")
    log.info("="*70)
    log.info("\nAll dataset files have been updated with opt_prompt column.")
    log.info("Original files have been backed up with .bak extension.")


if __name__ == '__main__':
    main()
