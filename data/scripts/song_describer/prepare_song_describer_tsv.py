#!/usr/bin/env python3
"""
Prepare TSV files for Song Describer dataset.
This script reads the song_describer.csv and creates train/val/test TSV files.
"""

import argparse
import logging
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger()


def prepare_song_describer_tsv(
    csv_path: str,
    audio_root: str,
    output_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_seed: int = 42,
    num_clips_per_audio: int = 20
):
    """
    Prepare train/val/test TSV files from song_describer.csv.
    Creates multiple entries per audio file (one for each clip to be extracted).
    
    Args:
        csv_path: Path to song_describer.csv
        audio_root: Root directory containing audio files
        output_dir: Output directory for TSV files
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
        test_ratio: Ratio of test data
        random_seed: Random seed for reproducibility
        num_clips_per_audio: Number of clips to extract per audio file
    """
    csv_path = Path(csv_path)
    audio_root = Path(audio_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    log.info(f"Reading CSV from {csv_path}")
    df = pd.read_csv(csv_path)
    
    log.info(f"Total entries in CSV: {len(df)}")
    
    # Filter valid entries (optional: filter by is_valid_subset if needed)
    # For now, we'll use all entries
    df_filtered = df.copy()
    
    # Check if audio files exist
    valid_entries = []
    missing_files = []
    
    log.info("Checking audio file existence...")
    for idx, row in df_filtered.iterrows():
        # CSV path is like "34/1004034.mp3" but actual file is "34/1004034.2min.mp3"
        # Need to add ".2min" before the extension
        csv_path = row['path']
        if csv_path.endswith('.mp3'):
            actual_path = csv_path.replace('.mp3', '.2min.mp3')
        else:
            actual_path = csv_path
        
        audio_path = audio_root / actual_path
        if audio_path.exists():
            valid_entries.append({
                'id': idx,
                'caption': row['caption'],
                'path': actual_path,  # Store the actual path with .2min
                'duration': row['duration'],
                'track_id': row['track_id']
            })
        else:
            missing_files.append(str(audio_path))
    
    log.info(f"Found {len(valid_entries)} valid audio files")
    log.info(f"Missing {len(missing_files)} audio files")
    
    if len(valid_entries) == 0:
        raise ValueError("No valid audio files found!")
    
    # Create DataFrame from valid entries
    df_valid = pd.DataFrame(valid_entries)
    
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
    
    log.info(f"Split sizes - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Expand each split to include multiple clips per audio
    log.info(f"Expanding to {num_clips_per_audio} clips per audio file...")
    
    def expand_clips(df, num_clips):
        """Expand dataframe to have one row per clip."""
        expanded_rows = []
        for _, row in df.iterrows():
            for clip_idx in range(num_clips):
                new_row = row.copy()
                # Create unique ID for each clip: base_id_clip_idx
                new_row['id'] = f"{row['id']}_{clip_idx}"
                expanded_rows.append(new_row)
        return pd.DataFrame(expanded_rows)
    
    train_expanded = expand_clips(train_df, num_clips_per_audio)
    val_expanded = expand_clips(val_df, num_clips_per_audio)
    test_expanded = expand_clips(test_df, num_clips_per_audio)
    
    log.info(f"Expanded sizes - Train: {len(train_expanded)}, Val: {len(val_expanded)}, Test: {len(test_expanded)}")
    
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
    
    # Also save full metadata for reference (with all clips)
    train_expanded.to_csv(output_dir / 'train-full.tsv', sep='\t', index=False)
    val_expanded.to_csv(output_dir / 'val-full.tsv', sep='\t', index=False)
    test_expanded.to_csv(output_dir / 'test-full.tsv', sep='\t', index=False)
    
    log.info("Full metadata saved for reference")
    
    return train_df, val_df, test_df


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare Song Describer TSV files')
    parser.add_argument('--csv_path', type=str, 
                       default='data/song_describer/song_describer.csv',
                       help='Path to song_describer.csv')
    parser.add_argument('--audio_root', type=str,
                       default='data/song_describer/audio',
                       help='Root directory containing audio files')
    parser.add_argument('--output_dir', type=str,
                       default='data/song_describer',
                       help='Output directory for TSV files')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                       help='Ratio of training data')
    parser.add_argument('--val_ratio', type=float, default=0.1,
                       help='Ratio of validation data')
    parser.add_argument('--test_ratio', type=float, default=0.1,
                       help='Ratio of test data')
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--num_clips', type=int, default=20,
                       help='Number of clips to extract per audio file')
    
    args = parser.parse_args()
    
    prepare_song_describer_tsv(
        csv_path=args.csv_path,
        audio_root=args.audio_root,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.random_seed,
        num_clips_per_audio=args.num_clips
    )
    
    log.info("Done!")
