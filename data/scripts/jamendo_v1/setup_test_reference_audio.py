#!/usr/bin/env python3
"""
Setup reference audio files for Jamendo V1 test set evaluation.

This script copies the original audio files from the Jamendo dataset
to the test-features cache directory for FAD metric computation.

The test TSV has IDs like "12345_mf_0" or "12345_qwen_0" where:
- 12345 is the base audio ID
- mf/qwen is the caption type
- 0 is the clip index

We need to extract the corresponding 10-second clips from the full audio files.
"""

import pandas as pd
import torchaudio
import torch
from pathlib import Path
from tqdm import tqdm
import json
import argparse
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger()


def extract_audio_clip(audio_path: Path, sample_id: str, duration: float, target_sr: int = 16000, seed: int = 42):
    """Extract a random clip from an audio file using deterministic seeding."""
    try:
        # Load audio
        waveform, sr = torchaudio.load(str(audio_path))
        
        # Resample if needed
        if sr != target_sr:
            resampler = torchaudio.transforms.Resample(sr, target_sr)
            waveform = resampler(waveform)
            sr = target_sr
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        # Calculate available duration
        audio_duration = waveform.shape[1] / sr
        
        if audio_duration < duration:
            # Audio is shorter than desired clip - pad it
            clip = waveform
            padding = int(duration * sr) - clip.shape[1]
            clip = torch.nn.functional.pad(clip, (0, padding))
        else:
            # Extract random clip with deterministic seed based on sample_id
            import random
            rng = random.Random(f"{seed}_{sample_id}")
            max_start = audio_duration - duration
            start_time = rng.uniform(0, max_start)
            
            start_sample = int(start_time * sr)
            end_sample = int((start_time + duration) * sr)
            clip = waveform[:, start_sample:end_sample]
        
        return clip, sr
    except Exception as e:
        log.error(f"Error extracting clip from {audio_path}: {e}")
        return None, None


def main():
    parser = argparse.ArgumentParser(description='Setup reference audio for Jamendo test set')
    parser.add_argument('--test_tsv', type=str, default='data/jamendo_v1/test-memmap.tsv',
                        help='Path to test TSV file')
    parser.add_argument('--test_full_tsv', type=str, default='data/jamendo_v1/test-full.tsv',
                        help='Path to test full TSV file with metadata')
    parser.add_argument('--audio_root', type=str, 
                        default='/home/hhhhaura/dmir_lab/datasets/jamendo/separated_full',
                        help='Root directory containing audio files')
    parser.add_argument('--cache_dir', type=str, default='data/jamendo_v1_t5clap/test-features',
                        help='Output directory for reference audio')
    parser.add_argument('--duration', type=float, default=10.0,
                        help='Duration of clips in seconds')
    parser.add_argument('--sample_rate', type=int, default=16000,
                        help='Target sample rate')
    
    args = parser.parse_args()
    
    test_tsv = Path(args.test_tsv)
    test_full_tsv = Path(args.test_full_tsv)
    audio_root = Path(args.audio_root)
    cache_dir = Path(args.cache_dir)
    
    log.info(f'Setting up reference audio for Jamendo test set...')
    
    # Create cache directory
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Load test TSV (memmap version - just id and caption)
    if not test_tsv.exists():
        log.error(f'Test TSV not found: {test_tsv}')
        return
    
    df_test = pd.read_csv(test_tsv, sep='\t')
    log.info(f'Loaded {len(df_test)} test samples from {test_tsv}')
    
    # Load test full TSV (has metadata including path and start_time)
    if not test_full_tsv.exists():
        log.error(f'Test full TSV not found: {test_full_tsv}')
        return
    
    df_full = pd.read_csv(test_full_tsv, sep='\t')
    log.info(f'Loaded {len(df_full)} entries from full TSV')
    
    # Create mapping from id to path
    id_to_path = {}
    for _, row in df_full.iterrows():
        id_to_path[row['id']] = row['path']
    
    # Process each test sample
    copied_count = 0
    missing_count = 0
    skipped_count = 0
    
    log.info('Extracting reference audio clips...')
    for idx, row in tqdm(df_test.iterrows(), total=len(df_test), desc='Processing'):
        sample_id = row['id']
        dest_file = cache_dir / f'{sample_id}.wav'
        
        # Skip if already exists
        if dest_file.exists():
            skipped_count += 1
            continue
        
        # Get path
        if sample_id not in id_to_path:
            log.warning(f'No path found for sample: {sample_id}')
            missing_count += 1
            continue
        
        audio_path = audio_root / id_to_path[sample_id]
        
        # Check if source file exists
        if not audio_path.exists():
            log.warning(f'Audio file not found: {audio_path}')
            missing_count += 1
            continue
        
        # Extract clip with deterministic random start time
        clip, sr = extract_audio_clip(audio_path, sample_id, args.duration, args.sample_rate)
        
        if clip is not None:
            try:
                torchaudio.save(str(dest_file), clip, sr)
                copied_count += 1
            except Exception as e:
                log.error(f'Error saving {dest_file}: {e}')
                missing_count += 1
        else:
            missing_count += 1
    
    log.info(f'\n{"="*60}')
    log.info(f'Reference audio setup complete!')
    log.info(f'{"="*60}')
    log.info(f'Extracted: {copied_count} clips')
    log.info(f'Skipped (already exist): {skipped_count} clips')
    log.info(f'Missing/Failed: {missing_count} clips')
    log.info(f'Cache directory: {cache_dir}')
    log.info(f'{"="*60}')
    
    if missing_count > 0:
        log.warning(f'\n{missing_count} audio clips could not be extracted.')
        log.warning(f'This might be because:')
        log.warning(f'  1. Some audio files are missing from the source directory')
        log.warning(f'  2. Audio files are corrupted or in an unsupported format')
        log.warning(f'  3. Metadata in the full TSV is incorrect')


if __name__ == '__main__':
    main()
