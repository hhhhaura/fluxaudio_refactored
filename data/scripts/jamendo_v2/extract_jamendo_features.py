#!/usr/bin/env python3
"""
Extract audio latents and text embeddings for Jamendo dataset.
This script processes instrumental audio files and captions to create NPZ files for training.

Each NPZ file contains:
- mean: VAE latent mean (shape: [latent_seq_len, latent_dim])
- std: VAE latent std (shape: [latent_seq_len, latent_dim])
- seq_cond: T5 text embeddings (shape: [77, 1024])
- glob_cond: CLAP text embeddings (shape: [512])
"""

import argparse
import logging
from pathlib import Path
import pandas as pd
import torch
import torchaudio
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F

from fluxaudio.model.utils.features_utils import FeaturesUtils

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger()


def load_and_preprocess_audio(
    audio_path: Path,
    target_sample_rate: int = 16000,
    target_duration: float = None,
    normalize: bool = True,
    num_clips: int = 1,
    random_seed: int = 42
) -> list[torch.Tensor]:
    """
    Load and preprocess audio file, extracting multiple random clips or full track.
    
    Args:
        audio_path: Path to audio file
        target_sample_rate: Target sample rate (16kHz for VAE)
        target_duration: Target duration in seconds for each clip (None = full track)
        normalize: Whether to normalize audio
        num_clips: Number of random clips to extract from the audio
        random_seed: Random seed for reproducibility
    
    Returns:
        List of preprocessed audio tensors, each of shape [num_samples]
    """
    # Load audio
    waveform, sample_rate = torchaudio.load(audio_path)
    
    # Convert to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    else:
        waveform = waveform
    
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
    
    # If target_duration is None, use full track
    if target_duration is None:
        clips = [waveform] * num_clips
    else:
        target_samples = int(target_sample_rate * target_duration)
        clips = []
        
        if total_samples < target_samples:
            # If audio is shorter than target, pad and return single clip
            padded = F.pad(waveform, (0, target_samples - total_samples))
            clips = [padded] * num_clips
        else:
            # Extract multiple random clips
            max_start = total_samples - target_samples
            
            # Set random seed for reproducibility
            rng = np.random.RandomState(random_seed)
            
            # Generate random start positions
            start_positions = rng.randint(0, max_start + 1, size=num_clips)
            
            for start_pos in start_positions:
                clip = waveform[start_pos:start_pos + target_samples]
                clips.append(clip)
    
    return clips


def extract_features_for_split(
    tsv_path: Path,
    audio_root: Path,
    output_npz_dir: Path,
    feature_utils: FeaturesUtils,
    device: str = 'cuda',
    num_clips_per_audio: int = 1,
    target_duration: float = None,
    random_seed: int = 42,
    batch_size: int = 1,
    process_id: int = 0,
    num_processes: int = 1
):
    """
    Extract features for a single split (train/val/test).
    
    Args:
        tsv_path: Path to TSV file with id and caption
        audio_root: Root directory containing audio files
        output_npz_dir: Output directory for NPZ files
        feature_utils: FeaturesUtils instance for encoding
        device: Device to use for processing
        num_clips_per_audio: Number of random clips to extract per audio file
        target_duration: Target duration in seconds (None = full track)
        random_seed: Random seed for reproducibility
        batch_size: Batch size for processing (default 1 for large files)
        process_id: ID of current process (0-indexed)
        num_processes: Total number of parallel processes
    """
    output_npz_dir.mkdir(parents=True, exist_ok=True)
    
    # Read TSV
    df = pd.read_csv(tsv_path, sep='\t', dtype={'id': str})
    
    # Partition data for parallel processing
    if num_processes > 1:
        total_samples = len(df)
        partition_size = (total_samples + num_processes - 1) // num_processes
        start_idx = process_id * partition_size
        end_idx = min(start_idx + partition_size, total_samples)
        df = df.iloc[start_idx:end_idx].reset_index(drop=True)
        log.info(f"Process {process_id}/{num_processes}: Processing samples {start_idx}-{end_idx} ({len(df)} samples)")
    else:
        log.info(f"Processing {len(df)} samples from {tsv_path}")
    
    log.info(f"Extracting {num_clips_per_audio} clips per audio file")
    if target_duration:
        log.info(f"Target duration: {target_duration}s")
    else:
        log.info(f"Using full track duration")
    
    # Load full metadata to get audio paths
    full_tsv_path = tsv_path.parent / tsv_path.name.replace('-memmap.tsv', '-full.tsv')
    if full_tsv_path.exists():
        df_full = pd.read_csv(full_tsv_path, sep='\t', dtype={'id': str})
        # Merge to get paths
        df = df.merge(df_full[['id', 'path', 'base_id']], on='id', how='left')
    else:
        raise ValueError(f"Full metadata file not found: {full_tsv_path}")
    
    successful = 0
    failed = 0
    total_clips_created = 0
    skipped_existing = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting features"):
        try:
            sample_id = row['id']
            caption = row['caption']
            audio_rel_path = row['path']
            base_id = row['base_id']
            
            # Check if NPZ already exists
            npz_path = output_npz_dir / f"{sample_id}.npz"
            if npz_path.exists():
                skipped_existing += 1
                if skipped_existing % 1000 == 0:
                    log.info(f"Skipped {skipped_existing} existing NPZ files...")
                continue
            
            # Construct audio path
            audio_path = audio_root / audio_rel_path
            
            if not audio_path.exists():
                log.warning(f"Audio file not found: {audio_path}")
                failed += 1
                continue
            
            # Extract clip index from sample_id (format: baseid_captiontype_clipidx)
            parts = sample_id.split('_')
            clip_idx = int(parts[-1])  # Last part is clip index
            
            # Load and preprocess audio - get single clip based on clip_idx
            clips = load_and_preprocess_audio(
                audio_path, 
                num_clips=num_clips_per_audio,
                target_duration=target_duration,
                random_seed=random_seed + int(base_id)  # Unique seed per audio
            )
            
            # Get the specific clip for this sample
            if clip_idx < len(clips):
                clip = clips[clip_idx]
            else:
                log.warning(f"Clip index {clip_idx} out of range for {sample_id}")
                failed += 1
                continue
            
            # Extract text embeddings
            with torch.no_grad():
                text_features, text_features_c = feature_utils.encode_text([caption])
                seq_cond = text_features.squeeze(0).cpu().numpy()    # [77, 1024]
                glob_cond = text_features_c.squeeze(0).cpu().numpy()  # [512]
            
            # Process clip
            clip_tensor = clip.unsqueeze(0).to(device)  # Add batch dimension
            
            # Extract audio latents for this clip
            with torch.no_grad():
                dist = feature_utils.encode_audio(clip_tensor)
                # VAE returns [batch, latent_dim, seq_len], need to transpose to [seq_len, latent_dim]
                latent_mean = dist.mean.squeeze(0).transpose(0, 1).cpu().numpy()
                latent_std = dist.std.squeeze(0).transpose(0, 1).cpu().numpy()
            
            # Save to NPZ
            np.savez(
                npz_path,
                mean=latent_mean.astype(np.float32),
                std=latent_std.astype(np.float32),
                seq_cond=seq_cond.astype(np.float32),
                glob_cond=glob_cond.astype(np.float32)
            )
            
            total_clips_created += 1
            successful += 1
            
            # Clear CUDA cache periodically to avoid memory issues
            if successful % 100 == 0:
                torch.cuda.empty_cache()
            
        except Exception as e:
            log.error(f"Error processing sample {row['id']}: {e}")
            failed += 1
            continue
    
    log.info(f"Successfully processed: {successful}/{len(df)} samples")
    log.info(f"Skipped existing: {skipped_existing}/{len(df)} samples")
    log.info(f"Failed: {failed}/{len(df)}")


def main():
    parser = argparse.ArgumentParser(description='Extract features for Jamendo dataset')
    parser.add_argument('--data_dir', type=str, 
                       default='/home/hhhhaura/dmir_lab/ICME26-ATTM/v1/data/jamendo_v1',
                       help='Data directory containing TSV files')
    parser.add_argument('--audio_root', type=str, 
                       default='/home/hhhhaura/dmir_lab/datasets/jamendo/separated_full',
                       help='Root directory containing audio files')
    parser.add_argument('--vae_ckpt', type=str, default='weights/v1-16.pth',
                       help='Path to VAE checkpoint')
    parser.add_argument('--vocoder_ckpt', type=str, default='weights/best_netG.pt',
                       help='Path to vocoder checkpoint')
    parser.add_argument('--encoder_config', type=str, 
                       default='config/encoders/encoders.yaml',
                       help='Path to encoder config')
    parser.add_argument('--splits', nargs='+', default=['train', 'val', 'test'],
                       help='Splits to process')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    parser.add_argument('--train_clips', type=int, default=5,
                       help='Number of clips per audio for training (should match TSV preparation)')
    parser.add_argument('--val_test_clips', type=int, default=1,
                       help='Number of clips per audio for val/test (should match TSV preparation)')
    parser.add_argument('--train_duration', type=float, default=10.0,
                       help='Target duration in seconds for training clips (default 10s)')
    parser.add_argument('--val_test_duration', type=float, default=10.0,
                       help='Target duration in seconds for val/test (default 10s)')
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed for clip sampling')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size for processing')
    parser.add_argument('--process_id', type=int, default=0,
                       help='ID of current process (0-indexed) for parallel processing')
    parser.add_argument('--num_processes', type=int, default=1,
                       help='Total number of parallel processes')
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    audio_root = Path(args.audio_root)
    
    # Initialize FeaturesUtils
    log.info("Initializing FeaturesUtils with T5-CLAP encoder...")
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
        log.info("Using CUDA")
    else:
        log.info("Using CPU")
    
    feature_utils.eval()
    
    # Process each split
    for split in args.splits:
        log.info(f"\n{'='*60}")
        log.info(f"Processing {split} split")
        log.info(f"{'='*60}")
        
        tsv_path = data_dir / f'{split}-memmap.tsv'
        output_npz_dir = data_dir / f'{split}-npz-t5-clap'
        
        if not tsv_path.exists():
            log.warning(f"TSV file not found: {tsv_path}, skipping...")
            continue
        
        # Use different parameters for train vs val/test
        if split == 'train':
            num_clips = args.train_clips
            target_duration = args.train_duration
        else:
            num_clips = args.val_test_clips
            target_duration = args.val_test_duration
        
        extract_features_for_split(
            tsv_path=tsv_path,
            audio_root=audio_root,
            output_npz_dir=output_npz_dir,
            feature_utils=feature_utils,
            device=args.device,
            num_clips_per_audio=num_clips,
            target_duration=target_duration,
            random_seed=args.random_seed,
            batch_size=args.batch_size,
            process_id=args.process_id,
            num_processes=args.num_processes
        )
    
    log.info("\n" + "="*60)
    log.info("Feature extraction completed!")
    log.info("="*60)
    log.info("\nNext steps:")
    log.info("1. Compute latent statistics:")
    log.info(f"   python -m fluxaudio.data.extraction.compute_latent_stats \\")
    log.info(f"       --npz_dir {data_dir}/train-npz-t5-clap \\")
    log.info(f"       --output_dir {data_dir}")
    log.info("\n2. Dataset config YAML files are ready in config/datasets/")
    log.info("3. Training config is ready: config/train_fluxaudio_s_t5clap_jamendo_v1.yaml")


if __name__ == '__main__':
    main()
