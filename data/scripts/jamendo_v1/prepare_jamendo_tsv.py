#!/usr/bin/env python3
"""
Prepare TSV files for Jamendo dataset with both MF and Qwen captions.
This script reads jamendo_mf.json and jamendo_qwen.json and creates train/val/test TSV files.
Each audio file will have TWO entries - one for each caption type.
"""

import argparse
import logging
from pathlib import Path
import pandas as pd
import json
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger()


def load_captions(mf_json_path: Path, qwen_json_path: Path):
    """Load both caption files and merge them."""
    log.info(f"Loading MF captions from {mf_json_path}")
    with open(mf_json_path, 'r') as f:
        mf_data = json.load(f)
    
    log.info(f"Loading Qwen captions from {qwen_json_path}")
    with open(qwen_json_path, 'r') as f:
        qwen_data = json.load(f)
    
    log.info(f"MF captions: {len(mf_data)}, Qwen captions: {len(qwen_data)}")
    
    # Create dictionaries keyed by path
    mf_dict = {item['path']: item['caption'] for item in mf_data}
    qwen_dict = {item['path']: item['caption'] for item in qwen_data}
    
    # Find common paths
    mf_paths = set(mf_dict.keys())
    qwen_paths = set(qwen_dict.keys())
    common_paths = mf_paths & qwen_paths
    
    log.info(f"Common paths: {len(common_paths)}")
    
    return mf_dict, qwen_dict, common_paths


def prepare_jamendo_tsv(
    mf_json_path: str,
    qwen_json_path: str,
    audio_root: str,
    output_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_seed: int = 42,
    train_clips_per_audio: int = 5,
    val_test_clips_per_audio: int = 1,
    max_val_samples: int = 1000,
    max_test_samples: int = 1000
):
    """
    Prepare train/val/test TSV files from Jamendo caption files.
    Training: Creates 2 × n entries per audio file (both MF and Qwen captions × n clips)
    Val/Test: Creates 1 entry per audio file (randomly selects MF or Qwen caption), limited to max samples
    
    Args:
        mf_json_path: Path to jamendo_mf.json
        qwen_json_path: Path to jamendo_qwen.json
        audio_root: Root directory containing separated_full audio files
        output_dir: Output directory for TSV files
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
        test_ratio: Ratio of test data
        random_seed: Random seed for reproducibility
        train_clips_per_audio: Number of clips per audio for training (default 5)
        val_test_clips_per_audio: Number of clips per audio for val/test (default 1)
        max_val_samples: Maximum number of validation samples (default 1000)
        max_test_samples: Maximum number of test samples (default 1000)
    """
    mf_json_path = Path(mf_json_path)
    qwen_json_path = Path(qwen_json_path)
    audio_root = Path(audio_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load captions
    mf_dict, qwen_dict, common_paths = load_captions(mf_json_path, qwen_json_path)
    
    # Check audio file existence and create base entries
    valid_base_entries = []
    missing_files = []
    
    log.info("Checking audio file existence...")
    for idx, path in enumerate(sorted(common_paths)):
        # Convert path from "00/1085700.mp3" to "00/1085700_instrumental.mp3"
        path_parts = path.rsplit('.', 1)
        instrumental_path = f"{path_parts[0]}_instrumental.mp3"
        
        audio_path = audio_root / instrumental_path
        
        if audio_path.exists():
            # Store base entry with both captions
            valid_base_entries.append({
                'base_id': idx,
                'mf_caption': mf_dict[path],
                'qwen_caption': qwen_dict[path],
                'path': instrumental_path,
                'original_path': path
            })
        else:
            missing_files.append(str(audio_path))
        
        if (idx + 1) % 5000 == 0:
            log.info(f"Processed {idx + 1}/{len(common_paths)} paths...")
    
    log.info(f"Found {len(valid_base_entries)} valid audio files")
    log.info(f"Missing {len(missing_files)} audio files")
    
    if len(valid_base_entries) == 0:
        raise ValueError("No valid audio files found!")
    
    # Create DataFrame from valid entries
    df_valid = pd.DataFrame(valid_base_entries)
    
    # Split into train/val/test
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "train_ratio + val_ratio + test_ratio must equal 1.0"
    
    # First split: train vs (val + test)
    train_df, temp_df = train_test_split(
        df_valid, 
        test_size=(val_ratio + test_ratio),
        random_state=random_seed
    )
    
    # Second split: val vs test
    val_size = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1 - val_size),
        random_state=random_seed
    )
    
    log.info(f"Split sizes - Train: {len(train_df)} audio files")
    log.info(f"             Val: {len(val_df)} audio files")
    log.info(f"             Test: {len(test_df)} audio files")
    
    # Create training samples: 2 caption types × n clips per audio
    log.info(f"Creating training samples: 2 caption types × {train_clips_per_audio} clips = {2 * train_clips_per_audio} samples per audio")
    train_rows = []
    for _, row in train_df.iterrows():
        # MF caption samples
        for clip_idx in range(train_clips_per_audio):
            train_rows.append({
                'id': f"{row['base_id']}_mf_{clip_idx}",
                'caption': row['mf_caption'],
                'caption_type': 'mf',
                'base_id': row['base_id'],
                'path': row['path'],
                'original_path': row['original_path']
            })
        # Qwen caption samples
        for clip_idx in range(train_clips_per_audio):
            train_rows.append({
                'id': f"{row['base_id']}_qwen_{clip_idx}",
                'caption': row['qwen_caption'],
                'caption_type': 'qwen',
                'base_id': row['base_id'],
                'path': row['path'],
                'original_path': row['original_path']
            })
    train_expanded = pd.DataFrame(train_rows)
    
    # Create val/test samples: randomly select 1 caption type per audio, limit to max samples
    log.info(f"Creating val/test samples: 1 randomly selected caption × {val_test_clips_per_audio} clip(s) per audio")
    log.info(f"Val/Test limits: max {max_val_samples} val samples, max {max_test_samples} test samples")
    import random
    rng = random.Random(random_seed)
    
    # Limit val/test dataframes to max audio files needed
    max_val_audio = max_val_samples // val_test_clips_per_audio
    max_test_audio = max_test_samples // val_test_clips_per_audio
    
    if len(val_df) > max_val_audio:
        log.info(f"Limiting val from {len(val_df)} to {max_val_audio} audio files")
        val_df = val_df.sample(n=max_val_audio, random_state=random_seed).reset_index(drop=True)
    
    if len(test_df) > max_test_audio:
        log.info(f"Limiting test from {len(test_df)} to {max_test_audio} audio files")
        test_df = test_df.sample(n=max_test_audio, random_state=random_seed).reset_index(drop=True)
    
    def create_val_test_samples(df, num_clips):
        rows = []
        for _, row in df.iterrows():
            # Randomly select caption type
            caption_type = rng.choice(['mf', 'qwen'])
            caption = row['mf_caption'] if caption_type == 'mf' else row['qwen_caption']
            
            for clip_idx in range(num_clips):
                rows.append({
                    'id': f"{row['base_id']}_{caption_type}_{clip_idx}",
                    'caption': caption,
                    'caption_type': caption_type,
                    'base_id': row['base_id'],
                    'path': row['path'],
                    'original_path': row['original_path']
                })
        return pd.DataFrame(rows)
    
    val_expanded = create_val_test_samples(val_df, val_test_clips_per_audio)
    test_expanded = create_val_test_samples(test_df, val_test_clips_per_audio)
    
    log.info(f"Expanded sizes - Train: {len(train_expanded)} samples ({len(train_df)} audio × {2 * train_clips_per_audio})")
    log.info(f"                 Val: {len(val_expanded)} samples ({len(val_df)} audio × {val_test_clips_per_audio})")
    log.info(f"                 Test: {len(test_expanded)} samples ({len(test_df)} audio × {val_test_clips_per_audio})")
    
    # Save TSV files (only id and caption columns for training)
    train_tsv = output_dir / 'train-memmap.tsv'
    val_tsv = output_dir / 'val-memmap.tsv'
    test_tsv = output_dir / 'test-memmap.tsv'
    
    # Save with id and caption columns
    train_expanded[['id', 'caption']].to_csv(train_tsv, sep='\t', index=False)
    val_expanded[['id', 'caption']].to_csv(val_tsv, sep='\t', index=False)
    test_expanded[['id', 'caption']].to_csv(test_tsv, sep='\t', index=False)
    
    log.info(f"Saved train TSV to {train_tsv}")
    log.info(f"Saved val TSV to {val_tsv}")
    log.info(f"Saved test TSV to {test_tsv}")
    
    # Also save full metadata for reference
    train_expanded.to_csv(output_dir / 'train-full.tsv', sep='\t', index=False)
    val_expanded.to_csv(output_dir / 'val-full.tsv', sep='\t', index=False)
    test_expanded.to_csv(output_dir / 'test-full.tsv', sep='\t', index=False)
    
    log.info("Full metadata saved for reference")
    
    # Print statistics
    log.info("\n" + "="*60)
    log.info("Dataset Statistics:")
    log.info("="*60)
    log.info(f"Total audio files: {len(df_valid)}")
    log.info(f"  Train audio files: {len(train_df)}")
    log.info(f"  Val audio files: {len(val_df)}")
    log.info(f"  Test audio files: {len(test_df)}")
    log.info(f"\nTotal samples:")
    log.info(f"  Train: {len(train_expanded)} samples ({len(train_df)} audio × 2 captions × {train_clips_per_audio} clips)")
    log.info(f"  Val: {len(val_expanded)} samples ({len(val_df)} audio × 1 caption × {val_test_clips_per_audio} clip(s))")
    log.info(f"  Test: {len(test_expanded)} samples ({len(test_df)} audio × 1 caption × {val_test_clips_per_audio} clip(s))")
    log.info(f"  Total: {len(train_expanded) + len(val_expanded) + len(test_expanded)} samples")
    
    return train_expanded, val_expanded, test_expanded


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare Jamendo TSV files')
    parser.add_argument('--mf_json', type=str, 
                       default='/home/hhhhaura/dmir_lab/datasets/jamendo/captions/jamendo_mf.json',
                       help='Path to jamendo_mf.json')
    parser.add_argument('--qwen_json', type=str,
                       default='/home/hhhhaura/dmir_lab/datasets/jamendo/captions/jamendo_qwen.json',
                       help='Path to jamendo_qwen.json')
    parser.add_argument('--audio_root', type=str,
                       default='/home/hhhhaura/dmir_lab/datasets/jamendo/separated_full',
                       help='Root directory containing separated_full audio files')
    parser.add_argument('--output_dir', type=str,
                       default='/home/hhhhaura/dmir_lab/ICME26-ATTM/v1/data/jamendo_v1',
                       help='Output directory for TSV files')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                       help='Ratio of training data')
    parser.add_argument('--val_ratio', type=float, default=0.1,
                       help='Ratio of validation data')
    parser.add_argument('--test_ratio', type=float, default=0.1,
                       help='Ratio of test data')
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--train_clips', type=int, default=5,
                       help='Number of clips per audio for training (default 5)')
    parser.add_argument('--val_test_clips', type=int, default=1,
                       help='Number of clips per audio for val/test (default 1)')
    parser.add_argument('--max_val_samples', type=int, default=1000,
                       help='Maximum number of validation samples (default 1000)')
    parser.add_argument('--max_test_samples', type=int, default=1000,
                       help='Maximum number of test samples (default 1000)')
    
    args = parser.parse_args()
    
    prepare_jamendo_tsv(
        mf_json_path=args.mf_json,
        qwen_json_path=args.qwen_json,
        audio_root=args.audio_root,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.random_seed,
        train_clips_per_audio=args.train_clips,
        val_test_clips_per_audio=args.val_test_clips,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples
    )
    
    log.info("Done!")
