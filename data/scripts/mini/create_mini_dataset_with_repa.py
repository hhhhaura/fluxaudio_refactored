#!/usr/bin/env python3
"""
Create a mini dataset from jamendo_v2 with REPA CLAP embeddings integrated.
This is a unified script that:
1. Samples a subset of data from jamendo_v2
2. Extracts VAE latents and text embeddings (T5 + CLAP text)
3. Extracts CLAP audio embeddings for REPA (z_t)
4. Saves everything in a single NPZ file per sample

Usage:
    python create_mini_dataset_with_repa.py [--train_samples 100] [--val_samples 10] [--test_samples 10]
"""

import argparse
import logging
import random
import shutil
from pathlib import Path
import pandas as pd
import torch
import torchaudio
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F
import laion_clap

from fluxaudio.model.utils.features_utils import FeaturesUtils

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger()

# Default paths
SOURCE_DATA_DIR = Path("/home/hhhhaura/dmir_lab/ICME26-ATTM/v2/data/jamendo_v2")
SOURCE_AUDIO_ROOT = Path("/home/hhhhaura/dmir_lab/datasets/jamendo/separated_full")
TARGET_DIR = Path("/home/hhhhaura/dmir_lab/ICME26-ATTM/v2/data/mini")

# Sample sizes
DEFAULT_TRAIN_SAMPLES = 2000
DEFAULT_VAL_SAMPLES = 50
DEFAULT_TEST_SAMPLES = 50


def load_and_preprocess_audio(
    audio_path: Path,
    target_sample_rate: int = 16000,
    target_duration: float = 10.0,
    normalize: bool = True,
    segment_idx: int = 0,
    random_seed: int = 42
) -> torch.Tensor:
    """Load and preprocess audio file, extracting a specific segment."""
    # Load audio
    waveform, sample_rate = torchaudio.load(audio_path)
    
    # Convert to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    
    # Resample if needed
    if sample_rate != target_sample_rate:
        resampler = torchaudio.transforms.Resample(
            sample_rate,
            target_sample_rate,
            lowpass_filter_width=64,
            rolloff=0.9475937167399596,
            resampling_method='sinc_interp_kaiser',
            beta=14.769656459379492,
        )
        waveform = resampler(waveform)
    
    # Remove channel dimension
    waveform = waveform.squeeze(0)
    
    # Normalize
    if normalize:
        abs_max = waveform.abs().max()
        if abs_max > 1e-6:
            waveform = waveform / abs_max * 0.95
    
    total_samples = waveform.shape[0]
    target_samples = int(target_sample_rate * target_duration)
    
    if total_samples < target_samples:
        # Pad if shorter
        waveform = F.pad(waveform, (0, target_samples - total_samples))
    else:
        # Extract specific segment
        max_start = total_samples - target_samples
        rng = np.random.RandomState(random_seed + segment_idx)
        start_pos = rng.randint(0, max_start + 1)
        waveform = waveform[start_pos:start_pos + target_samples]
    
    return waveform


def extract_clap_audio_embedding(clap_model, audio_path: Path, device='cuda') -> np.ndarray:
    """Extract CLAP audio embedding for REPA (z_t)."""
    # Load audio at 48kHz (CLAP's expected sample rate)
    audio, sr = torchaudio.load(audio_path)
    
    # Convert to mono
    if audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)
    
    # Resample to 48kHz if needed
    if sr != 48000:
        resampler = torchaudio.transforms.Resample(sr, 48000)
        audio = resampler(audio)
    
    # Move to device
    audio = audio.to(device)
    
    # Extract embedding
    with torch.no_grad():
        audio_input = audio.squeeze(0) if audio.dim() == 2 else audio
        audio_input = audio_input.unsqueeze(0)  # [1, samples]
        
        # Get CLAP audio embedding
        embedding = clap_model.get_audio_embedding_from_data(x=audio_input, use_tensor=True)
        embedding = embedding.squeeze(0).cpu().numpy()  # [512]
    
    return embedding


def sample_and_extract_split(
    split: str,
    num_samples: int,
    feature_utils: FeaturesUtils,
    clap_model,
    device: str = 'cuda',
    target_duration: float = 10.0,
    random_seed: int = 42,
    use_opt_prompt: bool = True
):
    """Sample data and extract all features (VAE latents, text embeddings, REPA CLAP)."""
    log.info(f"\n{'='*60}")
    log.info(f"Processing {split} split")
    log.info(f"{'='*60}")
    
    # Read source TSV
    source_tsv = SOURCE_DATA_DIR / f'{split}-memmap.tsv'
    if not source_tsv.exists():
        # Fallback to split-memmap-0.tsv for train split
        fallback_tsv = SOURCE_DATA_DIR / f'{split}-memmap-0.tsv'
        if fallback_tsv.exists():
            log.warning(f"Source TSV not found: {source_tsv}")
            log.info(f"Using fallback: {fallback_tsv}")
            source_tsv = fallback_tsv
        else:
            log.warning(f"Source TSV not found: {source_tsv}, skipping...")
            return 0
    
    df = pd.read_csv(source_tsv, sep='\t', dtype={'id': str})
    log.info(f"Total {split} samples in source: {len(df)}")
    
    # Sample IDs
    random.seed(random_seed)
    sampled_indices = random.sample(range(len(df)), min(num_samples, len(df)))
    df_sampled = df.iloc[sampled_indices].reset_index(drop=True)
    log.info(f"Sampled {len(df_sampled)} samples")
    
    # Load full metadata to get audio paths
    full_tsv_path = SOURCE_DATA_DIR / f'{split}-full.tsv'
    if not full_tsv_path.exists():
        # Fallback to split-full-0.tsv
        fallback_full_tsv = SOURCE_DATA_DIR / f'{split}-full-0.tsv'
        if fallback_full_tsv.exists():
            log.warning(f"Full metadata not found: {full_tsv_path}")
            log.info(f"Using fallback: {fallback_full_tsv}")
            full_tsv_path = fallback_full_tsv
        else:
            log.error(f"Full metadata not found: {full_tsv_path}")
            return 0
    
    df_full = pd.read_csv(full_tsv_path, sep='\t', dtype={'id': str})
    merge_cols = ['id', 'path', 'base_id']
    if 'segment_idx' in df_full.columns:
        merge_cols.append('segment_idx')
    df_sampled = df_sampled.merge(df_full[merge_cols], on='id', how='left')
    
    # Create output directories
    target_npz_dir = TARGET_DIR / f'{split}-npz-t5-clap'
    target_npz_dir.mkdir(parents=True, exist_ok=True)
    
    # Create TSV files for mini dataset
    target_memmap_tsv = TARGET_DIR / f'{split}-memmap.tsv'
    target_full_tsv = TARGET_DIR / f'{split}-full.tsv'
    
    # Track processed samples for TSV output
    processed_samples = []
    
    successful = 0
    failed = 0
    
    for idx, row in tqdm(df_sampled.iterrows(), total=len(df_sampled), desc=f"Extracting {split}"):
        try:
            sample_id = row['id']
            
            # Get caption (prefer opt_prompt if available)
            if use_opt_prompt and 'opt_prompt' in row and pd.notna(row['opt_prompt']):
                caption = row['opt_prompt']
            else:
                caption = row['caption']
            
            audio_rel_path = row['path']
            base_id = row['base_id']
            
            # Get segment index
            if 'segment_idx' in row and pd.notna(row['segment_idx']):
                segment_idx = int(row['segment_idx'])
            else:
                parts = sample_id.split('_')
                segment_idx = int(parts[-1])
            
            # Construct audio path
            audio_path = SOURCE_AUDIO_ROOT / audio_rel_path
            
            if not audio_path.exists():
                log.warning(f"Audio file not found: {audio_path}")
                failed += 1
                continue
            
            # 1. Load and preprocess audio for VAE (16kHz)
            clip_16k = load_and_preprocess_audio(
                audio_path,
                target_duration=target_duration,
                segment_idx=segment_idx,
                random_seed=random_seed + int(base_id)
            )
            
            # 2. Extract text embeddings (T5 + CLAP text)
            with torch.no_grad():
                text_features, text_features_c = feature_utils.encode_text([caption])
                seq_cond = text_features.squeeze(0).cpu().numpy()    # [128, 1024]
                glob_cond = text_features_c.squeeze(0).cpu().numpy()  # [512]
            
            # 3. Extract VAE latents
            clip_tensor = clip_16k.unsqueeze(0).to(device)
            with torch.no_grad():
                dist = feature_utils.encode_audio(clip_tensor)
                latent_mean = dist.mean.squeeze(0).transpose(0, 1).cpu().numpy()
                latent_std = dist.std.squeeze(0).transpose(0, 1).cpu().numpy()
            
            # 4. Extract CLAP audio embedding for REPA (z_t)
            z_t = extract_clap_audio_embedding(clap_model, audio_path, device)
            
            # 5. Save all features to NPZ
            npz_path = target_npz_dir / f"{sample_id}.npz"
            np.savez(
                npz_path,
                mean=latent_mean.astype(np.float32),        # VAE latent mean
                std=latent_std.astype(np.float32),          # VAE latent std
                seq_cond=seq_cond.astype(np.float32),       # T5 text embedding
                glob_cond=glob_cond.astype(np.float32),     # CLAP text embedding
                z_t=z_t.astype(np.float32)                  # CLAP audio embedding (REPA)
            )
            
            # Store sample metadata for TSV output
            processed_samples.append({
                'id': sample_id,
                'caption': caption,
                'path': audio_rel_path,
                'base_id': base_id,
                'segment_idx': segment_idx
            })
            
            successful += 1
            
            # Clear cache periodically
            if successful % 20 == 0:
                torch.cuda.empty_cache()
            
        except Exception as e:
            log.error(f"Error processing {row['id']}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
            continue
    
    # Save memmap TSV (id, caption only)
    if processed_samples:
        df_memmap = pd.DataFrame(processed_samples)[['id', 'caption']]
        df_memmap.to_csv(target_memmap_tsv, sep='\t', index=False)
        log.info(f"Saved memmap TSV to {target_memmap_tsv}")
        
        # Save full TSV (id, caption, path, base_id, segment_idx)
        df_full_out = pd.DataFrame(processed_samples)
        df_full_out.to_csv(target_full_tsv, sep='\t', index=False)
        log.info(f"Saved full TSV to {target_full_tsv}")
    else:
        log.warning(f"No samples processed for {split} split")
    
    log.info(f"Successfully processed: {successful}/{len(df_sampled)}")
    log.info(f"Failed: {failed}/{len(df_sampled)}")
    
    return successful


def main():
    parser = argparse.ArgumentParser(description='Create mini dataset with REPA embeddings')
    parser.add_argument('--train_samples', type=int, default=DEFAULT_TRAIN_SAMPLES,
                       help='Number of training samples')
    parser.add_argument('--val_samples', type=int, default=DEFAULT_VAL_SAMPLES,
                       help='Number of validation samples')
    parser.add_argument('--test_samples', type=int, default=DEFAULT_TEST_SAMPLES,
                       help='Number of test samples')
    parser.add_argument('--vae_ckpt', type=str, default='weights/v1-16.pth',
                       help='Path to VAE checkpoint')
    parser.add_argument('--vocoder_ckpt', type=str, default='weights/best_netG.pt',
                       help='Path to vocoder checkpoint')
    parser.add_argument('--encoder_config', type=str, default='config/encoders/encoders.yaml',
                       help='Path to encoder config')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    parser.add_argument('--duration', type=float, default=10.0,
                       help='Target duration in seconds')
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed for sampling')
    parser.add_argument('--use_opt_prompt', action='store_true', default=True,
                       help='Use optimized prompts if available')
    
    args = parser.parse_args()
    
    log.info("="*70)
    log.info("Mini Dataset Creation with REPA Embeddings")
    log.info("="*70)
    log.info(f"Source data: {SOURCE_DATA_DIR}")
    log.info(f"Source audio: {SOURCE_AUDIO_ROOT}")
    log.info(f"Target: {TARGET_DIR}")
    log.info(f"Train samples: {args.train_samples}")
    log.info(f"Val samples: {args.val_samples}")
    log.info(f"Test samples: {args.test_samples}")
    log.info(f"Device: {args.device}")
    
    # Create target directory
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    
    # Initialize FeaturesUtils for VAE and text encoders
    log.info("\nInitializing FeaturesUtils (VAE + T5 + CLAP text)...")
    feature_utils = FeaturesUtils(
        tod_vae_ckpt=args.vae_ckpt,
        bigvgan_vocoder_ckpt=args.vocoder_ckpt,
        enable_conditions=True,
        encoder_name='t5_clap',
        mode='16k',
        need_vae_encoder=True,
        encoder_config_path=args.encoder_config
    )
    
    if args.device == 'cuda' and torch.cuda.is_available():
        feature_utils = feature_utils.cuda()
        log.info("FeaturesUtils loaded on CUDA")
    else:
        feature_utils = feature_utils.cpu()
        log.info("FeaturesUtils loaded on CPU")
    
    feature_utils.eval()
    
    # Initialize CLAP model for audio embeddings (REPA)
    log.info("\nInitializing CLAP model for REPA audio embeddings...")
    clap_model = laion_clap.CLAP_Module(enable_fusion=False, device=args.device)
    clap_model.load_ckpt()  # Load default pretrained checkpoint
    log.info("CLAP model loaded")
    
    # Process each split
    total_processed = 0
    
    splits_config = [
        ('train', args.train_samples),
        ('val', args.val_samples),
        ('test', args.test_samples)
    ]
    
    for split, num_samples in splits_config:
        count = sample_and_extract_split(
            split=split,
            num_samples=num_samples,
            feature_utils=feature_utils,
            clap_model=clap_model,
            device=args.device,
            target_duration=args.duration,
            random_seed=args.random_seed,
            use_opt_prompt=args.use_opt_prompt
        )
        total_processed += count
    
    # Copy latent statistics from source
    log.info("\nCopying latent statistics...")
    for stat_file in ['latent_mean.pt', 'latent_std.pt']:
        source = SOURCE_DATA_DIR / stat_file
        target = TARGET_DIR / stat_file
        if source.exists():
            shutil.copy2(source, target)
            log.info(f"Copied {stat_file}")
        else:
            log.warning(f"Latent statistics not found: {source}")
    
    # Summary
    log.info("\n" + "="*70)
    log.info("Summary")
    log.info("="*70)
    log.info(f"Total samples processed: {total_processed}")
    log.info(f"Mini dataset created at: {TARGET_DIR}")
    log.info("\nEach NPZ file contains:")
    log.info("  - mean: VAE latent mean [latent_seq_len, latent_dim]")
    log.info("  - std: VAE latent std [latent_seq_len, latent_dim]")
    log.info("  - seq_cond: T5 text embedding [128, 1024]")
    log.info("  - glob_cond: CLAP text embedding [512]")
    log.info("  - z_t: CLAP audio embedding for REPA [512]")
    log.info("\nDataset is ready for REPA training!")
    log.info("Use config: config/train_mini_repa_test.yaml")


if __name__ == '__main__':
    main()
