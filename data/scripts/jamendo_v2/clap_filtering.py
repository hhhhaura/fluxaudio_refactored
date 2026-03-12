#!/usr/bin/env python3
"""
Phase 2: CLAP filtering on train data (parallelizable).
Processes a subset of train audio based on process_id and total_processes.
"""

import argparse
import logging
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torchaudio
from tqdm import tqdm
import sys
import os
import laion_clap

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger()


class CLAPScorer:
    """CLAP model for computing audio-text similarity scores."""
    
    def __init__(self, checkpoint_path: str, device: str = 'cuda'):
        log.info(f"Loading CLAP model from {checkpoint_path}")
        self.model = laion_clap.CLAP_Module(enable_fusion=False, device=device, amodel='HTSAT-base')
        self.model.load_ckpt(checkpoint_path)
        self.device = device
        
    def compute_score(self, audio_path: str, text_prompt: str) -> float:
        """Compute CLAP similarity score between audio and text."""
        audio_embed = self.model.get_audio_embedding_from_filelist([audio_path], use_tensor=True)
        text_embed = self.model.get_text_embedding([text_prompt], use_tensor=True)
        
        # Normalize embeddings
        audio_embed = audio_embed / audio_embed.norm(dim=-1, keepdim=True)
        text_embed = text_embed / text_embed.norm(dim=-1, keepdim=True)
        
        # Compute cosine similarity
        score = (audio_embed @ text_embed.T).item()
        return score


def extract_audio_segments(
    audio_path: Path,
    num_segments: int = 15,
    segment_duration: float = 10.0,
    sample_rate: int = 48000,
    random_seed: int = 42
) -> list[np.ndarray]:
    """Extract random segments from audio file."""
    try:
        audio, sr = torchaudio.load(str(audio_path))
        
        if sr != sample_rate:
            resampler = torchaudio.transforms.Resample(sr, sample_rate)
            audio = resampler(audio)
        
        # Convert to mono
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)
        
        audio = audio.squeeze().numpy()
        
        segment_samples = int(segment_duration * sample_rate)
        total_samples = len(audio)
        
        if total_samples < segment_samples:
            return []
        
        # Random segment extraction
        rng = np.random.RandomState(random_seed)
        max_start = total_samples - segment_samples
        
        segments = []
        for _ in range(num_segments):
            start = rng.randint(0, max_start + 1)
            segment = audio[start:start + segment_samples]
            segments.append(segment)
        
        return segments
    except Exception as e:
        log.error(f"Error loading audio {audio_path}: {e}")
        return []


def save_audio_segment(segment: np.ndarray, output_path: Path, sample_rate: int = 48000):
    """Save audio segment to file."""
    segment_tensor = torch.from_numpy(segment).unsqueeze(0)
    torchaudio.save(str(output_path), segment_tensor, sample_rate)


def clap_filtering(
    train_tsv: str,
    audio_root: str,
    output_dir: str,
    clap_checkpoint: str,
    process_id: int,
    total_processes: int,
    random_seed: int = 42,
    num_segments_per_audio: int = 15,
    top_k_segments: int = 6,
    clap_threshold_high: float = 0.33,
    clap_threshold_low: float = 0.2,
    segment_duration: float = 10.0,
    device: str = 'cuda'
):
    """CLAP filtering on subset of train data."""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_root = Path(audio_root)
    
    # Create temp directory for segments
    temp_segments_dir = output_dir / f'temp_segments_{process_id}'
    temp_segments_dir.mkdir(parents=True, exist_ok=True)
    
    log.info("="*60)
    log.info(f"Phase 2: CLAP Filtering (Process {process_id}/{total_processes})")
    log.info("="*60)
    
    # Load train IDs
    log.info(f"Loading train IDs from {train_tsv}")
    train_df = pd.read_csv(train_tsv, sep='\t')
    log.info(f"Total train audio: {len(train_df)}")
    
    # Split data for this process
    train_subset = train_df.iloc[process_id::total_processes].reset_index(drop=True)
    log.info(f"This process will handle {len(train_subset)} audio files")
    
    # Initialize CLAP scorer
    clap_scorer = CLAPScorer(clap_checkpoint, device=device)
    
    # Open output TSV files
    train_memmap_tsv = output_dir / f'train-memmap-{process_id}.tsv'
    train_full_tsv = output_dir / f'train-full-{process_id}.tsv'
    
    # Write headers
    with open(train_memmap_tsv, 'w') as f_tsv, open(train_full_tsv, 'w') as f_full:
        f_tsv.write('id\tcaption\tbucket\n')
        f_full.write('id\tcaption\tbucket\tclap_score\tcaption_type\tbase_id\tpath\tsegment_idx\n')
    
    total_samples = 0
    bucket_1_count = 0
    bucket_0_count = 0
    discarded_audio_count = 0
    
    import random
    rng = random.Random(random_seed)
    
    for _, row in tqdm(train_subset.iterrows(), total=len(train_subset), desc=f"CLAP filtering (GPU {process_id})"):
        # Path already includes _instrumental or _vocals suffix from split_data.py
        audio_path = audio_root / row['path']
        base_id = row['base_id']
        
        # Extract segments
        segments = extract_audio_segments(
            audio_path,
            num_segments=num_segments_per_audio,
            segment_duration=segment_duration,
            random_seed=random_seed + base_id
        )
        
        if len(segments) == 0:
            discarded_audio_count += 1
            continue
        
        # For each segment, randomly choose MF or Qwen caption
        segment_scores = []
        
        for seg_idx, segment in enumerate(segments):
            # Randomly select caption type for this segment
            caption_type = rng.choice(['mf', 'qwen'])
            caption = row['mf_caption'] if caption_type == 'mf' else row['qwen_caption']
            
            temp_seg_path = temp_segments_dir / f"{base_id}_{caption_type}_{seg_idx}.wav"
            save_audio_segment(segment, temp_seg_path)
            
            try:
                score = clap_scorer.compute_score(str(temp_seg_path), caption)
                segment_scores.append({
                    'segment_idx': seg_idx,
                    'score': score,
                    'path': temp_seg_path,
                    'caption_type': caption_type,
                    'caption': caption
                })
            except Exception as e:
                log.error(f"Error computing CLAP score for {temp_seg_path}: {e}")
        
        segment_scores.sort(key=lambda x: x['score'], reverse=True)
        
        # Select top 6 segments
        selected_segments = []
        for seg_info in segment_scores:
            if seg_info['score'] >= clap_threshold_high and len(selected_segments) < top_k_segments:
                selected_segments.append(seg_info)
        
        if len(selected_segments) < top_k_segments:
            for seg_info in segment_scores:
                if seg_info['score'] >= clap_threshold_low and seg_info not in selected_segments:
                    selected_segments.append(seg_info)
                    if len(selected_segments) >= top_k_segments:
                        break
        
        selected_segments = [s for s in selected_segments if s['score'] >= clap_threshold_low]
        
        if len(selected_segments) > 0:
            # Write entries for selected segments immediately
            with open(train_memmap_tsv, 'a') as f_tsv, open(train_full_tsv, 'a') as f_full:
                for seg_info in selected_segments:
                    bucket = 1 if seg_info['score'] >= clap_threshold_high else 0
                    
                    sample_id = f"{base_id}_{seg_info['caption_type']}_{seg_info['segment_idx']}"
                    caption = seg_info['caption']
                    
                    # Write to main TSV
                    f_tsv.write(f"{sample_id}\t{caption}\t{bucket}\n")
                    
                    # Write to full TSV
                    f_full.write(f"{sample_id}\t{caption}\t{bucket}\t{seg_info['score']}\t{seg_info['caption_type']}\t{base_id}\t{row['path']}\t{seg_info['segment_idx']}\n")
                    
                    # Update counters
                    total_samples += 1
                    if bucket == 1:
                        bucket_1_count += 1
                    else:
                        bucket_0_count += 1
        
        # Clean up temp segments
        for seg_info in segment_scores:
            if seg_info['path'].exists():
                seg_info['path'].unlink()
        
        if len(selected_segments) == 0:
            discarded_audio_count += 1
    
    log.info(f"\nProcess {process_id} completed:")
    log.info(f"  Total samples: {total_samples}")
    log.info(f"  Discarded audio files: {discarded_audio_count}/{len(train_subset)}")
    log.info(f"  Bucket 1 (CLAP>0.33): {bucket_1_count}")
    log.info(f"  Bucket 0 (0.2<CLAP<0.33): {bucket_0_count}")
    
    # Clean up temp directory
    import shutil
    if temp_segments_dir.exists():
        shutil.rmtree(temp_segments_dir)
    
    log.info(f"\nOutput files:")
    log.info(f"  {train_memmap_tsv}")
    log.info(f"  {train_full_tsv}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Phase 2: CLAP filtering (parallelizable)')
    parser.add_argument('--train_tsv', type=str,
                       default='/home/hhhhaura/dmir_lab/ICME26-ATTM/v2/data/jamendo_v2/train.tsv')
    parser.add_argument('--audio_root', type=str,
                       default='/home/hhhhaura/dmir_lab/datasets/jamendo/separated_full')
    parser.add_argument('--output_dir', type=str,
                       default='/home/hhhhaura/dmir_lab/ICME26-ATTM/v2/data/jamendo_v2')
    parser.add_argument('--clap_checkpoint', type=str,
                       default='/home/hhhhaura/dmir_lab/ICME26-ATTM/v1/weights/music_speech_audioset_epoch_15_esc_89.98.pt')
    parser.add_argument('--process_id', type=int, required=True,
                       help='Process ID (0-indexed)')
    parser.add_argument('--total_processes', type=int, required=True,
                       help='Total number of processes')
    parser.add_argument('--random_seed', type=int, default=42)
    parser.add_argument('--num_segments', type=int, default=15)
    parser.add_argument('--top_k_segments', type=int, default=6)
    parser.add_argument('--clap_threshold_high', type=float, default=0.33)
    parser.add_argument('--clap_threshold_low', type=float, default=0.2)
    parser.add_argument('--segment_duration', type=float, default=10.0)
    parser.add_argument('--device', type=str, default='cuda')
    
    args = parser.parse_args()
    
    clap_filtering(
        train_tsv=args.train_tsv,
        audio_root=args.audio_root,
        output_dir=args.output_dir,
        clap_checkpoint=args.clap_checkpoint,
        process_id=args.process_id,
        total_processes=args.total_processes,
        random_seed=args.random_seed,
        num_segments_per_audio=args.num_segments,
        top_k_segments=args.top_k_segments,
        clap_threshold_high=args.clap_threshold_high,
        clap_threshold_low=args.clap_threshold_low,
        segment_duration=args.segment_duration,
        device=args.device
    )
