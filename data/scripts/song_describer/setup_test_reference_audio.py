#!/usr/bin/env python3
"""
Setup reference audio files for Song Describer test set evaluation.

This script copies the original audio files from the Song Describer dataset
to the test-features cache directory, creating the proper mapping from
test TSV IDs to actual audio files.

The challenge is that test TSV has IDs like "1001_0_0" (song_segment_subsegment)
but audio files are named with the actual song IDs from the dataset.
"""

import pandas as pd
import shutil
from pathlib import Path
from tqdm import tqdm

# Paths
AUDIO_SOURCE_DIR = Path('data/song_describer/audio')
TEST_TSV = Path('data/song_describer/test-memmap-expanded.tsv')
CACHE_DIR = Path('data/song_describer/test-features')
CSV_FILE = Path('data/song_describer/song_describer.csv')

def main():
    print(f'Setting up reference audio for Song Describer test set...')
    
    # Create cache directory
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load the main CSV to get caption_id -> track_id -> path mapping
    if not CSV_FILE.exists():
        print(f'Error: CSV file not found: {CSV_FILE}')
        return
    
    print(f'Loading Song Describer CSV...')
    df_csv = pd.read_csv(CSV_FILE)
    print(f'Loaded {len(df_csv)} entries from CSV')
    
    # Create mapping: caption_id -> audio_path
    # CSV has columns: caption_id, track_id, path
    caption_to_path = {}
    for _, row in df_csv.iterrows():
        caption_id = str(row['caption_id'])
        audio_path = row['path']  # e.g., "47/1402647.mp3"
        caption_to_path[caption_id] = audio_path
    
    print(f'Created mapping for {len(caption_to_path)} caption IDs')
    
    # Load test TSV
    if not TEST_TSV.exists():
        print(f'Error: Test TSV not found: {TEST_TSV}')
        return
    
    df_test = pd.read_csv(TEST_TSV, sep='\t')
    print(f'Loaded {len(df_test)} test samples from {TEST_TSV}')
    
    # Process each test sample
    copied_count = 0
    missing_count = 0
    
    print('Copying reference audio files...')
    for idx, row in tqdm(df_test.iterrows(), total=len(df_test), desc='Processing'):
        sample_id = row['id']
        dest_file = CACHE_DIR / f'{sample_id}.wav'
        
        if dest_file.exists():
            continue
        
        # Extract caption ID (remove segment indices)
        # "522_0_0" -> "522", "1001_0" -> "1001"
        caption_id = str(sample_id).split('_')[0]
        
        # Look up the audio path in the mapping
        if caption_id in caption_to_path:
            audio_path = caption_to_path[caption_id]
            # The actual files have .2min.mp3 suffix instead of just .mp3
            audio_path_2min = audio_path.replace('.mp3', '.2min.mp3')
            
            # Try both versions
            source_file = AUDIO_SOURCE_DIR / audio_path_2min
            if not source_file.exists():
                source_file = AUDIO_SOURCE_DIR / audio_path
            
            if source_file.exists():
                try:
                    shutil.copy2(source_file, dest_file)
                    copied_count += 1
                except Exception as e:
                    print(f'Error copying {source_file}: {e}')
                    missing_count += 1
            else:
                missing_count += 1
                if missing_count <= 10:
                    print(f'Audio file not found: {audio_path_2min} or {audio_path}')
        else:
            missing_count += 1
            if missing_count <= 10:
                print(f'No mapping found for caption ID: {caption_id} (sample: {sample_id})')
    
    print(f'\n{"="*60}')
    print(f'Reference audio setup complete!')
    print(f'{"="*60}')
    print(f'Copied: {copied_count} files')
    print(f'Missing: {missing_count} files')
    print(f'Cache directory: {CACHE_DIR}')
    print(f'{"="*60}')
    
    if missing_count > 0:
        print(f'\nNote: {missing_count} audio files could not be found.')
        print(f'This might be because:')
        print(f'  1. The test TSV IDs don\'t directly map to audio filenames')
        print(f'  2. Some audio files are missing from the source directory')
        print(f'  3. The ID format has changed between dataset versions')

if __name__ == '__main__':
    main()
