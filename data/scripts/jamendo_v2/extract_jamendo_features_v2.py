#!/usr/bin/env python3
"""
Extract audio latents and text embeddings for Jamendo dataset v2.
This version handles the new TSV format with opt_prompt and bucket columns.

Each NPZ file contains:
- mean: VAE latent mean (shape: [latent_seq_len, latent_dim])
- std: VAE latent std (shape: [latent_seq_len, latent_dim])
- seq_cond: T5 text embeddings from opt_prompt (shape: [128, 1024])
- glob_cond: CLAP text embeddings from opt_prompt (shape: [512])
- z_t: CLAP audio embeddings for REPA (shape: [512])

Usage:
  # Process all samples
  python extract_jamendo_features_v2.py --splits train
  
  # Parallel processing (4 processes)
  python extract_jamendo_features_v2.py --splits train --process_id 0 --num_processes 4
  python extract_jamendo_features_v2.py --splits train --process_id 1 --num_processes 4
  ...
  
  # Process specific interval (overrides process_id/num_processes)
  python extract_jamendo_features_v2.py --splits train --start_idx 0 --end_idx 1000
  python extract_jamendo_features_v2.py --splits train --start_idx 1000 --end_idx 2000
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
import laion_clap

from fluxaudio.model.utils.features_utils import FeaturesUtils

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger()


def load_and_preprocess_audio(
    audio_path: Path,
    target_sample_rate: int = 16000,
    target_duration: float = 10.0,
    normalize: bool = True,
    segment_idx: int = 0,
    random_seed: int = 42
) -> torch.Tensor:
    """
    Load and preprocess audio file, extracting a specific segment.
    
    Args:
        audio_path: Path to audio file
        target_sample_rate: Target sample rate (16kHz for VAE)
        target_duration: Target duration in seconds
        normalize: Whether to normalize audio
        segment_idx: Which segment to extract (for reproducibility)
        random_seed: Random seed for reproducibility
    
    Returns:
        Preprocessed audio tensor of shape [num_samples]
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
    target_samples = int(target_sample_rate * target_duration)
    
    if total_samples < target_samples:
        # If audio is shorter than target, pad
        waveform = F.pad(waveform, (0, target_samples - total_samples))
    else:
        # Extract specific segment based on segment_idx
        max_start = total_samples - target_samples
        
        # Use random seed to generate reproducible start position
        rng = np.random.RandomState(random_seed + segment_idx)
        start_pos = rng.randint(0, max_start + 1)
        
        waveform = waveform[start_pos:start_pos + target_samples]
    
    return waveform


def extract_clap_audio_embedding(clap_model, audio_path: Path, device='cuda') -> np.ndarray:
    """Extract CLAP audio embedding for REPA (z_t).
    
    Args:
        clap_model: CLAP model instance
        audio_path: Path to audio file
        device: Device to use
    
    Returns:
        CLAP audio embedding of shape [512]
    """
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


def extract_features_for_split(
    tsv_path: Path,
    audio_root: Path,
    output_npz_dir: Path,
    feature_utils: FeaturesUtils,
    clap_model,
    device: str = 'cuda',
    target_duration: float = 10.0,
    random_seed: int = 42,
    process_id: int = 0,
    num_processes: int = 1,
    start_idx: int = None,
    end_idx: int = None,
    use_opt_prompt: bool = True
):
    """
    Extract features for a single split (train/val/test).
    
    Args:
        tsv_path: Path to TSV file with id, caption, opt_prompt, (bucket for train)
        audio_root: Root directory containing audio files
        output_npz_dir: Output directory for NPZ files
        feature_utils: FeaturesUtils instance for encoding
        clap_model: CLAP model instance for REPA audio embeddings
        device: Device to use for processing
        target_duration: Target duration in seconds
        random_seed: Random seed for reproducibility
        process_id: ID of current process (0-indexed)
        num_processes: Total number of parallel processes
        start_idx: Start index of samples to process (inclusive, overrides process_id/num_processes)
        end_idx: End index of samples to process (exclusive, overrides process_id/num_processes)
        use_opt_prompt: Whether to use opt_prompt for embeddings (default True)
    """
    output_npz_dir.mkdir(parents=True, exist_ok=True)
    
    # Read TSV
    df = pd.read_csv(tsv_path, sep='\t', dtype={'id': str})
    
    # Check which columns are present
    has_bucket = 'bucket' in df.columns
    has_opt_prompt = 'opt_prompt' in df.columns
    
    log.info(f"TSV columns: {df.columns.tolist()}")
    log.info(f"Has bucket column: {has_bucket}")
    log.info(f"Has opt_prompt column: {has_opt_prompt}")
    
    # Partition data for parallel processing
    total_samples = len(df)
    
    # If start_idx and end_idx are specified, use them directly (overrides process_id/num_processes)
    if start_idx is not None and end_idx is not None:
        # Validate indices
        start_idx = max(0, start_idx)
        end_idx = min(end_idx, total_samples)
        
        if start_idx >= end_idx:
            log.warning(f"Invalid interval: start_idx={start_idx} >= end_idx={end_idx}. No samples to process.")
            return
        
        df = df.iloc[start_idx:end_idx].reset_index(drop=True)
        log.info(f"Processing samples {start_idx}-{end_idx} ({len(df)} samples) [interval mode]")
    elif start_idx is not None or end_idx is not None:
        log.warning("Both --start_idx and --end_idx must be specified together. Falling back to process_id/num_processes mode.")
        # Fall through to process_id/num_processes mode
        if num_processes > 1:
            partition_size = (total_samples + num_processes - 1) // num_processes
            start = process_id * partition_size
            end = min(start + partition_size, total_samples)
            df = df.iloc[start:end].reset_index(drop=True)
            log.info(f"Process {process_id}/{num_processes}: Processing samples {start}-{end} ({len(df)} samples)")
        else:
            log.info(f"Processing {len(df)} samples from {tsv_path}")
    elif num_processes > 1:
        partition_size = (total_samples + num_processes - 1) // num_processes
        start = process_id * partition_size
        end = min(start + partition_size, total_samples)
        df = df.iloc[start:end].reset_index(drop=True)
        log.info(f"Process {process_id}/{num_processes}: Processing samples {start}-{end} ({len(df)} samples)")
    else:
        log.info(f"Processing {len(df)} samples from {tsv_path}")
    
    log.info(f"Target duration: {target_duration}s")
    log.info(f"Using {'opt_prompt' if use_opt_prompt and has_opt_prompt else 'caption'} for text embeddings")
    
    # Load metadata to get audio paths
    # First try to merge with full file, then fall back to reconstructing from original train.tsv
    full_tsv_path = tsv_path.parent / tsv_path.name.replace('-memmap.tsv', '-full.tsv')
    
    if full_tsv_path.exists():
        df_full = pd.read_csv(full_tsv_path, sep='\t', dtype={'id': str}, low_memory=False)
        
        # Merge on id to get path, base_id, and segment_idx
        merge_cols = ['id', 'path', 'base_id']
        if 'segment_idx' in df_full.columns:
            merge_cols.append('segment_idx')
        
        df = df.merge(df_full[merge_cols], on='id', how='left')
        
        # Check for missing paths after merge
        missing_paths = df['path'].isna().sum()
        if missing_paths > 0:
            log.warning(f"Found {missing_paths} rows with missing paths from full file")
            log.warning(f"Attempting to reconstruct from original train.tsv...")
            
            # Load original train.tsv to get base_id -> path mapping
            orig_train_tsv = tsv_path.parent / 'train.tsv'
            if orig_train_tsv.exists():
                df_orig = pd.read_csv(orig_train_tsv, sep='\t', dtype={'base_id': int})
                base_id_to_path = dict(zip(df_orig['base_id'], df_orig['path']))
                
                # Extract base_id and segment_idx from ID for rows with missing paths
                # Use apply to safely extract from each ID string
                def extract_base_id(row):
                    if pd.notna(row['path']):
                        return row.get('base_id', None)
                    try:
                        parts = str(row['id']).split('_')
                        return int(parts[0])
                    except (ValueError, IndexError):
                        return None
                
                def extract_segment_idx(row):
                    if pd.notna(row['path']):
                        return row.get('segment_idx', 0)
                    try:
                        parts = str(row['id']).split('_')
                        return int(parts[2]) if len(parts) > 2 else 0
                    except (ValueError, IndexError):
                        return 0
                
                # Only update rows with missing paths
                missing_mask = df['path'].isna()
                if 'base_id' not in df.columns:
                    df['base_id'] = None
                if 'segment_idx' not in df.columns:
                    df['segment_idx'] = 0
                    
                # Extract base_id and segment_idx for missing rows
                missing_df = df[missing_mask].copy()
                missing_df['base_id'] = missing_df.apply(extract_base_id, axis=1)
                missing_df['segment_idx'] = missing_df.apply(extract_segment_idx, axis=1)
                missing_df['path'] = missing_df['base_id'].map(base_id_to_path)
                
                # Update the main dataframe
                df.loc[missing_mask, 'base_id'] = missing_df['base_id'].values
                df.loc[missing_mask, 'segment_idx'] = missing_df['segment_idx'].values
                df.loc[missing_mask, 'path'] = missing_df['path'].values
                
                still_missing = df['path'].isna().sum()
                log.info(f"Reconstructed paths for {missing_paths - still_missing} rows")
                if still_missing > 0:
                    log.warning(f"Still missing {still_missing} paths - these will be skipped")
            else:
                log.warning(f"Original train.tsv not found at {orig_train_tsv}")
    else:
        raise ValueError(f"Full metadata file not found: {full_tsv_path}")
    
    successful = 0
    failed = 0
    skipped_existing = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting features"):
        try:
            sample_id = row['id']
            
            # Skip if path is missing (NaN from failed merge)
            if pd.isna(row['path']):
                failed += 1
                continue
            
            # Use opt_prompt if available and requested, otherwise use caption
            if use_opt_prompt and has_opt_prompt and pd.notna(row['opt_prompt']):
                caption = row['opt_prompt']
            else:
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
            
            # Construct audio path (path already includes _instrumental or _vocals suffix from split_data.py)
            audio_path = audio_root / audio_rel_path
            
            if not audio_path.exists():
                log.warning(f"Audio file not found: {audio_path}")
                failed += 1
                continue
            
            # Extract segment index from sample_id or use from metadata
            if 'segment_idx' in row and pd.notna(row['segment_idx']):
                segment_idx = int(row['segment_idx'])
            else:
                # Parse from sample_id (format: baseid_captiontype_segmentidx)
                parts = sample_id.split('_')
                segment_idx = int(parts[-1])  # Last part is segment index
            
            # Load and preprocess audio - get specific segment
            clip = load_and_preprocess_audio(
                audio_path, 
                target_duration=target_duration,
                segment_idx=segment_idx,
                random_seed=random_seed + int(base_id)  # Unique seed per audio
            )
            
            # Extract text embeddings
            with torch.no_grad():
                text_features, text_features_c = feature_utils.encode_text([caption])
                seq_cond = text_features.squeeze(0).cpu().numpy()    # [128, 1024]
                glob_cond = text_features_c.squeeze(0).cpu().numpy()  # [512]
            
            # Process clip
            clip_tensor = clip.unsqueeze(0).to(device)  # Add batch dimension
            
            # Extract audio latents
            with torch.no_grad():
                dist = feature_utils.encode_audio(clip_tensor)
                # VAE returns [batch, latent_dim, seq_len], need to transpose to [seq_len, latent_dim]
                latent_mean = dist.mean.squeeze(0).transpose(0, 1).cpu().numpy()
                latent_std = dist.std.squeeze(0).transpose(0, 1).cpu().numpy()
            
            # Extract CLAP audio embedding for REPA (z_t)
            z_t = extract_clap_audio_embedding(clap_model, audio_path, device)
            
            # Save to NPZ
            np.savez(
                npz_path,
                mean=latent_mean.astype(np.float32),
                std=latent_std.astype(np.float32),
                seq_cond=seq_cond.astype(np.float32),
                glob_cond=glob_cond.astype(np.float32),
                z_t=z_t.astype(np.float32)
            )
            
            successful += 1
            
            # Clear CUDA cache periodically to avoid memory issues
            if successful % 100 == 0:
                torch.cuda.empty_cache()
            
        except Exception as e:
            log.error(f"Error processing sample {row['id']}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
            continue
    
    log.info(f"Successfully processed: {successful}/{len(df)} samples")
    log.info(f"Skipped existing: {skipped_existing}/{len(df)} samples")
    log.info(f"Failed: {failed}/{len(df)}")


def main():
    parser = argparse.ArgumentParser(description='Extract features for Jamendo dataset v2')
    parser.add_argument('--data_dir', type=str, 
                       default='/home/hhhhaura/dmir_lab/ICME26-ATTM/v2/data/jamendo_v2',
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
    parser.add_argument('--duration', type=float, default=10.0,
                       help='Target duration in seconds (default 10s)')
    parser.add_argument('--random_seed', type=int, default=42,
                       help='Random seed for segment sampling')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size for processing')
    parser.add_argument('--process_id', type=int, default=0,
                       help='ID of current process (0-indexed) for parallel processing')
    parser.add_argument('--num_processes', type=int, default=1,
                       help='Total number of parallel processes')
    parser.add_argument('--start_idx', type=int, default=None,
                       help='Start index of samples to process (inclusive). If specified with --end_idx, overrides --process_id and --num_processes')
    parser.add_argument('--end_idx', type=int, default=None,
                       help='End index of samples to process (exclusive). If specified with --start_idx, overrides --process_id and --num_processes')
    parser.add_argument('--use_opt_prompt', action='store_true', default=True,
                       help='Use opt_prompt for text embeddings (default True)')
    parser.add_argument('--use_caption', dest='use_opt_prompt', action='store_false',
                       help='Use original caption for text embeddings instead of opt_prompt')
    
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
    
    # Initialize CLAP model for audio embeddings (REPA)
    log.info("Initializing CLAP model for REPA audio embeddings...")
    clap_model = laion_clap.CLAP_Module(enable_fusion=False, device=args.device)
    clap_model.load_ckpt()  # Load default pretrained checkpoint
    log.info("CLAP model loaded")
    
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
            clap_model=clap_model,
            device=args.device,
            target_duration=args.duration,
            random_seed=args.random_seed,
            process_id=args.process_id,
            num_processes=args.num_processes,
            start_idx=args.start_idx,
            end_idx=args.end_idx,
            use_opt_prompt=args.use_opt_prompt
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
    log.info("3. Training config is ready: config/train_fluxaudio_s_t5clap_jamendo_v2.yaml")
    log.info("\nEach NPZ file now contains:")
    log.info("  - mean: VAE latent mean [latent_seq_len, latent_dim]")
    log.info("  - std: VAE latent std [latent_seq_len, latent_dim]")
    log.info("  - seq_cond: T5 text embedding [128, 1024]")
    log.info("  - glob_cond: CLAP text embedding [512]")
    log.info("  - z_t: CLAP audio embedding for REPA [512]")


if __name__ == '__main__':
    main()
