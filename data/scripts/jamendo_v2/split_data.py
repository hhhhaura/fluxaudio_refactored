#!/usr/bin/env python3
"""
Phase 1: Split data into train/val/test and create val/test TSVs.
Outputs train.tsv with only IDs for later CLAP filtering.
"""

import argparse
import logging
from pathlib import Path
import json
import pandas as pd
import random

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger()


def load_captions(mf_json_path: str, qwen_json_path: str):
    """Load caption files and return dictionaries."""
    with open(mf_json_path, 'r') as f:
        mf_data = json.load(f)
    with open(qwen_json_path, 'r') as f:
        qwen_data = json.load(f)
    
    mf_dict = {item['path']: item['caption'] for item in mf_data}
    qwen_dict = {item['path']: item['caption'] for item in qwen_data}
    
    mf_paths = set(mf_dict.keys())
    qwen_paths = set(qwen_dict.keys())
    common_paths = mf_paths & qwen_paths
    
    log.info(f"MF captions: {len(mf_dict)}, Qwen captions: {len(qwen_dict)}")
    log.info(f"Common paths: {len(common_paths)}")
    
    return mf_dict, qwen_dict, common_paths


def split_data(
    mf_json_path: str,
    qwen_json_path: str,
    audio_root: str,
    output_dir: str,
    random_seed: int = 42,
    max_val_samples: int = 1000,
    max_test_samples: int = 1000,
    use_optimized_captions: bool = True
):
    """Split data and create val/test TSVs, output train IDs."""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_root = Path(audio_root)
    
    log.info("="*60)
    log.info("Phase 1: Data Splitting")
    log.info("="*60)
    
    # Load captions (use optimized versions if available)
    if use_optimized_captions:
        mf_opt = Path(mf_json_path).parent / 'jamendo_mf_optimized.tsv'
        qwen_opt = Path(qwen_json_path).parent / 'jamendo_qwen_optimized.tsv'
        
        if mf_opt.exists() and qwen_opt.exists():
            log.info("Using pre-optimized captions from Phase 0 (TSV format)")
            mf_df = pd.read_csv(mf_opt, sep='\t')
            qwen_df = pd.read_csv(qwen_opt, sep='\t')
            
            mf_dict = {row['path']: row['caption'] for _, row in mf_df.iterrows()}
            qwen_dict = {row['path']: row['caption'] for _, row in qwen_df.iterrows()}
            
            mf_paths = set(mf_dict.keys())
            qwen_paths = set(qwen_dict.keys())
            common_paths = mf_paths & qwen_paths
            
            log.info(f"MF captions: {len(mf_dict)}, Qwen captions: {len(qwen_dict)}")
            log.info(f"Common paths: {len(common_paths)}")
        else:
            log.warning("Optimized captions not found, using original captions")
            mf_dict, qwen_dict, common_paths = load_captions(mf_json_path, qwen_json_path)
    else:
        mf_dict, qwen_dict, common_paths = load_captions(mf_json_path, qwen_json_path)
    
    # Check audio file existence (handle _instrumental and _vocals suffixes)
    valid_base_entries = []
    missing_files = []
    
    log.info("Checking audio file existence...")
    for path in common_paths:
        # Try original path first
        audio_path = audio_root / path
        
        # If not found, try with _instrumental and _vocals suffixes
        if not audio_path.exists():
            base_path = path.rsplit('.', 1)[0]  # Remove extension
            ext = path.rsplit('.', 1)[1] if '.' in path else 'mp3'
            
            instrumental_path = audio_root / f"{base_path}_instrumental.{ext}"
            vocals_path = audio_root / f"{base_path}_vocals.{ext}"
            
            if instrumental_path.exists():
                audio_path = instrumental_path
                actual_path = f"{base_path}_instrumental.{ext}"
            elif vocals_path.exists():
                audio_path = vocals_path
                actual_path = f"{base_path}_vocals.{ext}"
            else:
                missing_files.append(path)
                continue
        else:
            actual_path = path
        
        valid_base_entries.append({
            'path': actual_path,
            'original_path': path,
            'mf_caption': mf_dict[path],
            'qwen_caption': qwen_dict[path]
        })
    
    log.info(f"Valid audio files: {len(valid_base_entries)}")
    log.info(f"Missing audio files: {len(missing_files)}")
    
    # Create dataframe
    df_valid = pd.DataFrame(valid_base_entries)
    df_valid['base_id'] = range(len(df_valid))
    
    # Shuffle and split
    df_shuffled = df_valid.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    
    # Limit val/test first
    val_df = df_shuffled.iloc[:max_val_samples].copy()
    test_df = df_shuffled.iloc[max_val_samples:max_val_samples + max_test_samples].copy()
    train_df = df_shuffled.iloc[max_val_samples + max_test_samples:].copy()
    
    log.info(f"\nSplit sizes:")
    log.info(f"  Train: {len(train_df)} audio files")
    log.info(f"  Val: {len(val_df)} audio files")
    log.info(f"  Test: {len(test_df)} audio files")
    
    # Create val/test TSVs
    log.info("\n" + "="*60)
    log.info("Creating val/test TSVs...")
    log.info("="*60)
    
    rng = random.Random(random_seed)
    
    def create_val_test_samples_incremental(df, split_name):
        tsv_path = output_dir / f'{split_name}-memmap.tsv'
        full_tsv_path = output_dir / f'{split_name}-full.tsv'
        
        # Write headers
        with open(tsv_path, 'w') as f_tsv, open(full_tsv_path, 'w') as f_full:
            f_tsv.write('id\tcaption\n')
            f_full.write('id\tcaption\tcaption_type\tbase_id\tpath\toriginal_path\n')
        
        count = 0
        for _, row in df.iterrows():
            caption_type = rng.choice(['mf', 'qwen'])
            caption = row['mf_caption'] if caption_type == 'mf' else row['qwen_caption']
            sample_id = f"{row['base_id']}_{caption_type}_0"
            
            with open(tsv_path, 'a') as f_tsv, open(full_tsv_path, 'a') as f_full:
                f_tsv.write(f"{sample_id}\t{caption}\n")
                f_full.write(f"{sample_id}\t{caption}\t{caption_type}\t{row['base_id']}\t{row['path']}\t{row['original_path']}\n")
            count += 1
        
        return count
    
    val_count = create_val_test_samples_incremental(val_df, 'val')
    test_count = create_val_test_samples_incremental(test_df, 'test')
    
    log.info(f"Val samples: {val_count}")
    log.info(f"Test samples: {test_count}")
    
    # Save train IDs only
    log.info("\n" + "="*60)
    log.info("Saving train audio IDs...")
    log.info("="*60)
    
    train_tsv = output_dir / 'train.tsv'
    train_df[['base_id', 'path', 'mf_caption', 'qwen_caption']].to_csv(train_tsv, sep='\t', index=False)
    
    log.info(f"Saved {len(train_df)} train audio IDs to {train_tsv}")
    
    log.info("\n" + "="*60)
    log.info("Phase 1 completed!")
    log.info("="*60)
    log.info(f"\nOutput files:")
    log.info(f"  Val TSVs: {output_dir}/val-memmap.tsv, val-full.tsv")
    log.info(f"  Test TSVs: {output_dir}/test-memmap.tsv, test-full.tsv")
    log.info(f"  Train IDs: {output_dir}/train.tsv")
    log.info(f"\nNext: Run CLAP filtering on train data (parallelizable)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Phase 1: Split data and create val/test TSVs')
    parser.add_argument('--mf_json', type=str, 
                       default='/home/hhhhaura/dmir_lab/datasets/jamendo/captions/jamendo_mf.json')
    parser.add_argument('--qwen_json', type=str,
                       default='/home/hhhhaura/dmir_lab/datasets/jamendo/captions/jamendo_qwen.json')
    parser.add_argument('--audio_root', type=str,
                       default='/home/hhhhaura/dmir_lab/datasets/jamendo/separated_full')
    parser.add_argument('--output_dir', type=str,
                       default='/home/hhhhaura/dmir_lab/ICME26-ATTM/v2/data/jamendo_v2')
    parser.add_argument('--random_seed', type=int, default=42)
    parser.add_argument('--max_val_samples', type=int, default=1000)
    parser.add_argument('--max_test_samples', type=int, default=1000)
    parser.add_argument('--use_optimized_captions', action='store_true', default=True)
    parser.add_argument('--use_original_captions', dest='use_optimized_captions', action='store_false')
    
    args = parser.parse_args()
    
    split_data(
        mf_json_path=args.mf_json,
        qwen_json_path=args.qwen_json,
        audio_root=args.audio_root,
        output_dir=args.output_dir,
        random_seed=args.random_seed,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
        use_optimized_captions=args.use_optimized_captions
    )
