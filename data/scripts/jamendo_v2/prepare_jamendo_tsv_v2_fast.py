#!/usr/bin/env python3
"""
FAST version of prepare_jamendo_tsv_v2.py
Skips prompt optimization during TSV creation - can be added later as a separate step.
This makes TSV preparation ~100x faster.
"""

import argparse
import logging
from pathlib import Path
import pandas as pd
import json
import numpy as np
import torch
import librosa
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import laion_clap

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger()


class CLAPScorer:
    """Computes CLAP similarity scores between audio and text."""
    
    def __init__(self, checkpoint_path: str, device="cuda"):
        log.info("Loading CLAP model...")
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = laion_clap.CLAP_Module(enable_fusion=False, amodel='HTSAT-base', device=self.device)
        self.model.load_ckpt(checkpoint_path)
        log.info(f"CLAP model loaded on {self.device}")
    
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
        audio, _ = librosa.load(str(audio_path), sr=sample_rate, mono=True)
        total_duration = len(audio) / sample_rate
        segment_samples = int(segment_duration * sample_rate)
        
        segments = []
        
        if total_duration <= segment_duration:
            if len(audio) < segment_samples:
                audio = np.pad(audio, (0, segment_samples - len(audio)))
            segments = [audio[:segment_samples]] * num_segments
        else:
            rng = np.random.RandomState(random_seed)
            max_start = len(audio) - segment_samples
            
            for _ in range(num_segments):
                start_idx = rng.randint(0, max_start + 1)
                segment = audio[start_idx:start_idx + segment_samples]
                segments.append(segment)
        
        return segments
    except Exception as e:
        log.error(f"Error extracting segments from {audio_path}: {e}")
        return []


def save_audio_segment(segment: np.ndarray, output_path: Path, sample_rate: int = 48000):
    """Save audio segment to file."""
    import soundfile as sf
    sf.write(str(output_path), segment, sample_rate)


def load_captions(mf_json_path: Path, qwen_json_path: Path):
    """Load both caption files and merge them."""
    log.info(f"Loading MF captions from {mf_json_path}")
    with open(mf_json_path, 'r') as f:
        mf_data = json.load(f)
    
    log.info(f"Loading Qwen captions from {qwen_json_path}")
    with open(qwen_json_path, 'r') as f:
        qwen_data = json.load(f)
    
    log.info(f"MF captions: {len(mf_data)}, Qwen captions: {len(qwen_data)}")
    
    mf_dict = {item['path']: item['caption'] for item in mf_data}
    qwen_dict = {item['path']: item['caption'] for item in qwen_data}
    
    mf_paths = set(mf_dict.keys())
    qwen_paths = set(qwen_dict.keys())
    common_paths = mf_paths & qwen_paths
    
    log.info(f"Common paths: {len(common_paths)}")
    
    return mf_dict, qwen_dict, common_paths


def prepare_jamendo_tsv_fast(
    mf_json_path: str,
    qwen_json_path: str,
    audio_root: str,
    output_dir: str,
    clap_checkpoint: str,
    random_seed: int = 42,
    num_segments_per_audio: int = 15,
    top_k_segments: int = 6,
    clap_threshold_high: float = 0.33,
    clap_threshold_low: float = 0.2,
    segment_duration: float = 10.0,
    max_val_samples: int = 1000,
    max_test_samples: int = 1000,
    temp_segments_dir: str = None,
    use_optimized_captions: bool = True
):
    """
    FAST version: Uses pre-optimized captions from Phase 0.
    If use_optimized_captions=True, looks for *_optimized.json files.
    """
    mf_json_path = Path(mf_json_path)
    qwen_json_path = Path(qwen_json_path)
    audio_root = Path(audio_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if temp_segments_dir is None:
        temp_segments_dir = output_dir / 'temp_segments'
    temp_segments_dir = Path(temp_segments_dir)
    temp_segments_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize CLAP scorer only (no Qwen optimizer)
    clap_scorer = CLAPScorer(clap_checkpoint)
    
    # Load captions (use optimized versions if available)
    if use_optimized_captions:
        mf_opt = Path(mf_json_path).parent / 'jamendo_mf_optimized.tsv'
        qwen_opt = Path(qwen_json_path).parent / 'jamendo_qwen_optimized.tsv'
        
        if mf_opt.exists() and qwen_opt.exists():
            log.info("Using pre-optimized captions from Phase 0 (TSV format)")
            # Load from TSV files
            import pandas as pd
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
            log.warning(f"Run phase0_optimize_captions.py first for better results")
            mf_dict, qwen_dict, common_paths = load_captions(mf_json_path, qwen_json_path)
    else:
        mf_dict, qwen_dict, common_paths = load_captions(mf_json_path, qwen_json_path)
    
    # Check audio file existence
    valid_base_entries = []
    missing_files = []
    
    log.info("Checking audio file existence...")
    for idx, path in enumerate(sorted(common_paths)):
        path_parts = path.rsplit('.', 1)
        instrumental_path = f"{path_parts[0]}_instrumental.mp3"
        
        audio_path = audio_root / instrumental_path
        
        if audio_path.exists():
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
    
    # Create DataFrame and split
    df_valid = pd.DataFrame(valid_base_entries)
    df_valid = df_valid.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    
    val_df = df_valid.iloc[:max_val_samples].copy()
    test_df = df_valid.iloc[max_val_samples:max_val_samples + max_test_samples].copy()
    train_df = df_valid.iloc[max_val_samples + max_test_samples:].copy()
    
    log.info(f"Split sizes (val/test limited to {max_val_samples}/{max_test_samples}):")
    log.info(f"  Train: {len(train_df)} audio files")
    log.info(f"  Val: {len(val_df)} audio files")
    log.info(f"  Test: {len(test_df)} audio files")
    
    # ========== Process Training Data with CLAP Filtering ==========
    log.info("\n" + "="*60)
    log.info("Processing TRAINING data with CLAP filtering (FAST mode - no prompt optimization)...")
    log.info("="*60)
    
    # Open TSV files for incremental writing
    train_tsv = output_dir / 'train-memmap.tsv'
    train_full_tsv = output_dir / 'train-full.tsv'
    
    # Write headers
    with open(train_tsv, 'w') as f_tsv, open(train_full_tsv, 'w') as f_full:
        f_tsv.write('id\tcaption\tbucket\n')
        f_full.write('id\tcaption\tbucket\tclap_score\tcaption_type\tbase_id\tpath\tsegment_idx\n')
    
    train_rows = []
    discarded_audio_count = 0
    total_samples = 0
    bucket_1_count = 0
    bucket_0_count = 0
    
    import random
    rng = random.Random(random_seed)
    
    for _, row in tqdm(train_df.iterrows(), total=len(train_df), desc="Processing training audio"):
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
        
        # Select top 6 segments (changed from 3)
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
            with open(train_tsv, 'a') as f_tsv, open(train_full_tsv, 'a') as f_full:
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
    
    log.info(f"Training data processed:")
    log.info(f"  Total samples: {total_samples}")
    log.info(f"  Discarded audio files: {discarded_audio_count}/{len(train_df)}")
    log.info(f"  Bucket 1 (CLAP>0.33): {bucket_1_count}")
    log.info(f"  Bucket 0 (0.2<CLAP<0.33): {bucket_0_count}")
    
    # ========== Process Val/Test Data ==========
    log.info("\n" + "="*60)
    log.info("Processing VAL/TEST data (FAST mode)...")
    log.info("="*60)
    
    import random
    rng = random.Random(random_seed)
    
    def create_val_test_samples_incremental(df, split_name, output_dir):
        tsv_path = output_dir / f'{split_name}-memmap.tsv'
        full_tsv_path = output_dir / f'{split_name}-full.tsv'
        
        # Write headers
        with open(tsv_path, 'w') as f_tsv, open(full_tsv_path, 'w') as f_full:
            f_tsv.write('id\tcaption\n')
            f_full.write('id\tcaption\tcaption_type\tbase_id\tpath\toriginal_path\n')
        
        count = 0
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing {split_name}"):
            caption_type = rng.choice(['mf', 'qwen'])
            caption = row['mf_caption'] if caption_type == 'mf' else row['qwen_caption']
            sample_id = f"{row['base_id']}_{caption_type}_0"
            
            with open(tsv_path, 'a') as f_tsv, open(full_tsv_path, 'a') as f_full:
                f_tsv.write(f"{sample_id}\t{caption}\n")
                f_full.write(f"{sample_id}\t{caption}\t{caption_type}\t{row['base_id']}\t{row['path']}\t{row['original_path']}\n")
            count += 1
        
        return count
    
    val_count = create_val_test_samples_incremental(val_df, 'val', output_dir)
    test_count = create_val_test_samples_incremental(test_df, 'test', output_dir)
    
    log.info(f"Val samples: {val_count}")
    log.info(f"Test samples: {test_count}")
    
    # ========== TSV Files Already Saved Incrementally ==========
    log.info("\n" + "="*60)
    log.info("TSV files saved incrementally during processing")
    log.info("="*60)
    
    train_tsv = output_dir / 'train-memmap.tsv'
    val_tsv = output_dir / 'val-memmap.tsv'
    test_tsv = output_dir / 'test-memmap.tsv'
    
    log.info(f"Train TSV: {train_tsv}")
    log.info(f"Val TSV: {val_tsv}")
    log.info(f"Test TSV: {test_tsv}")
    log.info(f"Full metadata TSVs also saved")
    
    # Clean up temp directory
    import shutil
    if temp_segments_dir.exists():
        shutil.rmtree(temp_segments_dir)
        log.info("Cleaned up temporary segments directory")
    
    # Print statistics
    log.info("\n" + "="*60)
    log.info("Dataset Statistics:")
    log.info("="*60)
    log.info(f"Total audio files: {len(df_valid)}")
    log.info(f"  Train audio files: {len(train_df)}")
    log.info(f"  Val audio files: {len(val_df)}")
    log.info(f"  Test audio files: {len(test_df)}")
    log.info(f"\nTotal samples:")
    log.info(f"  Train: {total_samples} samples")
    log.info(f"  Val: {val_count} samples")
    log.info(f"  Test: {test_count} samples")
    log.info(f"  Total: {total_samples + val_count + test_count} samples")
    log.info(f"\nNOTE: opt_prompt column not included (FAST mode)")
    log.info(f"      Run merge_optimized_prompts.py later if needed")
    
    return total_samples, val_count, test_count


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare Jamendo TSV files v2 (FAST mode)')
    parser.add_argument('--mf_json', type=str, 
                       default='/home/hhhhaura/dmir_lab/datasets/jamendo/captions/jamendo_mf.json')
    parser.add_argument('--qwen_json', type=str,
                       default='/home/hhhhaura/dmir_lab/datasets/jamendo/captions/jamendo_qwen.json')
    parser.add_argument('--audio_root', type=str,
                       default='/home/hhhhaura/dmir_lab/datasets/jamendo/separated_full')
    parser.add_argument('--output_dir', type=str,
                       default='/home/hhhhaura/dmir_lab/ICME26-ATTM/v2/data/jamendo_v2')
    parser.add_argument('--clap_checkpoint', type=str,
                       default='/home/hhhhaura/dmir_lab/ICME26-ATTM/v1/weights/music_speech_audioset_epoch_15_esc_89.98.pt')
    parser.add_argument('--random_seed', type=int, default=42)
    parser.add_argument('--num_segments', type=int, default=15)
    parser.add_argument('--top_k_segments', type=int, default=6)
    parser.add_argument('--clap_threshold_high', type=float, default=0.33)
    parser.add_argument('--clap_threshold_low', type=float, default=0.2)
    parser.add_argument('--segment_duration', type=float, default=10.0)
    parser.add_argument('--max_val_samples', type=int, default=1000)
    parser.add_argument('--max_test_samples', type=int, default=1000)
    parser.add_argument('--use_optimized_captions', action='store_true', default=True,
                       help='Use pre-optimized captions from Phase 0 (default: True)')
    parser.add_argument('--use_original_captions', dest='use_optimized_captions', action='store_false',
                       help='Use original captions instead of optimized')
    
    args = parser.parse_args()
    
    prepare_jamendo_tsv_fast(
        mf_json_path=args.mf_json,
        qwen_json_path=args.qwen_json,
        audio_root=args.audio_root,
        output_dir=args.output_dir,
        clap_checkpoint=args.clap_checkpoint,
        random_seed=args.random_seed,
        num_segments_per_audio=args.num_segments,
        top_k_segments=args.top_k_segments,
        clap_threshold_high=args.clap_threshold_high,
        clap_threshold_low=args.clap_threshold_low,
        segment_duration=args.segment_duration,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
        use_optimized_captions=args.use_optimized_captions
    )
    
    log.info("Done!")
