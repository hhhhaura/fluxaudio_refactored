#!/usr/bin/env python3
"""
Extract audio latents and text embeddings for Song Describer dataset.
This script processes audio files and captions to create NPZ files for training.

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
    target_duration: float = 10.0,
    normalize: bool = True,
    num_clips: int = 20,
    random_seed: int = 42
) -> list[torch.Tensor]:
    """
    Load and preprocess audio file, extracting multiple random clips.
    
    Args:
        audio_path: Path to audio file
        target_sample_rate: Target sample rate (16kHz for VAE)
        target_duration: Target duration in seconds for each clip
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
    
    target_samples = int(target_sample_rate * target_duration)
    total_samples = waveform.shape[0]
    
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
    num_clips_per_audio: int = 20,
    random_seed: int = 42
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
        random_seed: Random seed for reproducibility
    """
    output_npz_dir.mkdir(parents=True, exist_ok=True)
    
    # Read TSV
    df = pd.read_csv(tsv_path, sep='\t', dtype={'id': str})
    log.info(f"Processing {len(df)} samples from {tsv_path}")
    log.info(f"Extracting {num_clips_per_audio} clips per audio file")
    
    # Load full metadata to get audio paths
    full_tsv_path = tsv_path.parent / tsv_path.name.replace('-memmap.tsv', '-full.tsv')
    if full_tsv_path.exists():
        df_full = pd.read_csv(full_tsv_path, sep='\t', dtype={'id': str})
        # Merge to get paths
        df = df.merge(df_full[['id', 'path']], on='id', how='left')
    else:
        raise ValueError(f"Full metadata file not found: {full_tsv_path}")
    
    successful = 0
    failed = 0
    total_clips_created = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting features"):
        try:
            base_id = row['id']
            caption = row['caption']
            audio_rel_path = row['path']
            
            # Construct audio path
            audio_path = audio_root / audio_rel_path
            
            if not audio_path.exists():
                log.warning(f"Audio file not found: {audio_path}")
                failed += 1
                continue
            
            # Load and preprocess audio - get multiple clips
            clips = load_and_preprocess_audio(
                audio_path, 
                num_clips=num_clips_per_audio,
                random_seed=random_seed + int(base_id)  # Unique seed per audio
            )
            
            # Extract text embeddings once (same for all clips from this audio)
            with torch.no_grad():
                text_features, text_features_c = feature_utils.encode_text([caption])
                seq_cond = text_features.squeeze(0).cpu().numpy()    # [77, 1024]
                glob_cond = text_features_c.squeeze(0).cpu().numpy()  # [512]
            
            # Process each clip
            for clip_idx, clip in enumerate(clips):
                clip_tensor = clip.unsqueeze(0).to(device)  # Add batch dimension
                
                # Extract audio latents for this clip
                with torch.no_grad():
                    dist = feature_utils.encode_audio(clip_tensor)
                    # VAE returns [batch, latent_dim, seq_len], need to transpose to [seq_len, latent_dim]
                    latent_mean = dist.mean.squeeze(0).transpose(0, 1).cpu().numpy()  # [312, 20]
                    latent_std = dist.std.squeeze(0).transpose(0, 1).cpu().numpy()    # [312, 20]
                
                # Save to NPZ with unique ID: base_id_clip_idx
                sample_id = f"{base_id}_{clip_idx}"
                npz_path = output_npz_dir / f"{sample_id}.npz"
                np.savez(
                    npz_path,
                    mean=latent_mean.astype(np.float32),
                    std=latent_std.astype(np.float32),
                    seq_cond=seq_cond.astype(np.float32),
                    glob_cond=glob_cond.astype(np.float32)
                )
                
                total_clips_created += 1
            
            successful += 1
            
        except Exception as e:
            log.error(f"Error processing sample {row['id']}: {e}")
            failed += 1
            continue
    
    log.info(f"Successfully processed: {successful}/{len(df)} audio files")
    log.info(f"Total clips created: {total_clips_created}")
    log.info(f"Failed: {failed}/{len(df)}")


def main():
    parser = argparse.ArgumentParser(description='Extract features for Song Describer dataset')
    parser.add_argument('--data_dir', type=str, default='data/song_describer',
                       help='Data directory containing TSV files')
    parser.add_argument('--audio_root', type=str, default='data/song_describer/audio',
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
    parser.add_argument('--num_clips', type=int, default=20,
                       help='Number of random 10s clips to extract per 2min audio file')
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed for clip sampling')
    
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
        
        extract_features_for_split(
            tsv_path=tsv_path,
            audio_root=audio_root,
            output_npz_dir=output_npz_dir,
            feature_utils=feature_utils,
            device=args.device,
            num_clips_per_audio=args.num_clips,
            random_seed=args.random_seed
        )
    
    log.info("\n" + "="*60)
    log.info("Feature extraction completed!")
    log.info("="*60)
    log.info("\nNext steps:")
    log.info("1. Compute latent statistics:")
    log.info(f"   python -m fluxaudio.data.extraction.compute_latent_stats \\")
    log.info(f"       --npz_dir {data_dir}/train-npz-t5-clap \\")
    log.info(f"       --output_dir {data_dir}")
    log.info("\n2. Create dataset config YAML file")
    log.info("3. Update training config to include song_describer dataset")


if __name__ == '__main__':
    main()
