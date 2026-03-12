import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import logging
import os
from argparse import ArgumentParser
from pathlib import Path
import torch
import torchaudio
import yaml
from fluxaudio.eval_utils import (generate_fm, setup_eval_logging)
from fluxaudio.model.sequence_config import CONFIG_16K
from fluxaudio.model.flow_matching import FlowMatching
from fluxaudio.model.networks import FluxAudio, get_flux_audio
from fluxaudio.model.utils.features_utils import FeaturesUtils
from av_bench.evaluate import evaluate
from av_bench.extract import extract
from tqdm import tqdm

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


log = logging.getLogger()


@torch.inference_mode()
def main():
    setup_eval_logging()

    parser = ArgumentParser(description='FluxAudio Evaluation - Configuration via YAML only')
    
    # Only accept config file location - all other parameters come from YAML
    parser.add_argument('--config-path', type=str, required=True,
                        help='Path to config directory (e.g., config)')
    parser.add_argument('--config-name', type=str, required=True,
                        help='Config file name (e.g., eval_fluxaudio_s_t5clap.yaml)')
    
    args = parser.parse_args()
    
    # Load all configuration from YAML file
    config_file = Path(args.config_path) / args.config_name
    if not config_file.exists():
        raise FileNotFoundError(f'Config file not found: {config_file}')
    
    log.info(f'Loading configuration from {config_file}')
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    # Extract all parameters from config (no command-line overrides allowed)
    # Model configuration
    if 'model' not in config:
        raise ValueError('Config file must contain "model" section')
    model_name = config['model']['name']
    model_config_path = config['model']['config_path']
    model_path = config['model']['checkpoint']
    use_rope = config['model'].get('use_rope', False)
    
    # Encoder configuration
    if 'encoder' not in config:
        raise ValueError('Config file must contain "encoder" section')
    encoder_name = config['encoder']['name']
    encoder_config_path = config['encoder']['config_path']
    
    # Dataset configuration
    dataset_config_path = None
    if 'dataset' in config and 'config_path' in config['dataset']:
        dataset_config_path = config['dataset']['config_path']
    
    # Generation parameters
    if 'generation' not in config:
        raise ValueError('Config file must contain "generation" section')
    cfg_strength = config['generation']['cfg_strength']
    num_steps = config['generation']['num_steps']
    seed = config['generation'].get('seed', 42)
    
    # Evaluation parameters
    if 'evaluation' not in config:
        raise ValueError('Config file must contain "evaluation" section')
    test_set = config['evaluation']['test_set']
    gt_cache = config['evaluation'].get('gt_cache')
    duration = config['evaluation'].get('duration', 10.0)
    
    # Latent statistics
    if 'latent_mean_path' not in config or 'latent_std_path' not in config:
        raise ValueError('Config file must contain "latent_mean_path" and "latent_std_path"')
    latent_mean_path = config['latent_mean_path']
    latent_std_path = config['latent_std_path']
    
    # Output settings
    output_dir = Path(config.get('output_dir', './output'))
    full_precision = config.get('full_precision', False)
    vram_reserve_ratio = config.get('vram_reserve_ratio', 0.0)
    

    seq_cfg = CONFIG_16K  # we only support 16k for now
    mode = '16k'

    output_dir = output_dir.expanduser()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float32 if full_precision else torch.bfloat16

    output_dir.mkdir(parents=True, exist_ok=True)
    

    # Load encoder config to get empty string paths and glob_cond_dim
    log.info(f'Loading encoder config from {encoder_config_path}')
    with open(encoder_config_path, 'r') as f:
        encoder_configs = yaml.safe_load(f)
    
    if 'cond_encoder_sets' not in encoder_configs or encoder_name not in encoder_configs['cond_encoder_sets']:
        raise ValueError(f"Encoder {encoder_name} not found in {encoder_config_path}")
    
    encoder_config = encoder_configs['cond_encoder_sets'][encoder_name]
    
    # Load empty string features
    empty_string_paths = encoder_config['empty_string_paths']
    seq_cond_path = empty_string_paths['seq_cond']
    glob_cond_path = empty_string_paths['glob_cond']
    # condition dimensions 
    glob_cond_dim = encoder_config['glob_cond_dim']
    seq_cond_dim = encoder_config['seq_cond_dim']
    seq_cond_seq_len = encoder_config['seq_cond_seq_len']

    log.info(f'Loading empty string seq_cond from {seq_cond_path}')
    empty_seq_cond = torch.load(seq_cond_path, weights_only=True)[0].squeeze(0)
    
    if glob_cond_path is not None:
        log.info(f'Loading empty string glob_cond from {glob_cond_path}')
        empty_glob_cond = torch.load(glob_cond_path, weights_only=True)[0].squeeze(0)
    else:
        empty_glob_cond = None
        log.info('No global conditioning for this encoder')
    
    # Load model config and merge with overrides
    log.info(f'Loading model config from {model_config_path}')
    with open(model_config_path, 'r') as f:
        model_configs = yaml.safe_load(f)
    
    if model_name not in model_configs:
        raise ValueError(f"Model {model_name} not found in {model_config_path}")
    
    model_config = model_configs[model_name].copy()
    
    # Load latent statistics (required for proper normalization)
    log.info(f'Loading latent statistics from {latent_mean_path} and {latent_std_path}')
    latent_mean = torch.load(latent_mean_path, weights_only=True)
    latent_std = torch.load(latent_std_path, weights_only=True)
    
    # Build model kwargs matching training code
    model_kwargs = {
        'latent_mean': latent_mean,
        'latent_std': latent_std,
        'empty_seq_cond': empty_seq_cond,
        'empty_glob_cond': empty_glob_cond,
        'glob_cond_dim': glob_cond_dim,
        'seq_cond_dim': seq_cond_dim,
        'seq_cond_seq_len': seq_cond_seq_len
    }
    
    # Add all model config parameters
    for key in ['latent_dim',  'hidden_dim', 'depth', 'fused_depth', 
                'num_heads', 'mlp_ratio', 'latent_seq_len']:
        if key in model_config:
            model_kwargs[key] = model_config[key]
    
    # Override use_rope if specified
    model_kwargs['use_rope'] = use_rope
    
    # Create model with explicit parameters (config_path=None like training code)
    log.info(f'Creating model {model_name} with config: {model_kwargs}')
    net: FluxAudio = get_flux_audio(model_name,
                                    config_path=None,  # Don't load from file, use merged config
                                    **model_kwargs).to(device, dtype).eval()
    
    # Load checkpoint and handle EMA format
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    
    # Check checkpoint metadata compatibility if available
    if 'metadata' in checkpoint:
        metadata = checkpoint['metadata']
        log.info("=" * 70)
        log.info("CHECKPOINT METADATA FOUND - Verifying compatibility...")
        log.info(f"  Checkpoint Model: {metadata.get('model_name', 'N/A')}")
        log.info(f"  Checkpoint Encoder: {metadata.get('encoder_name', 'N/A')}")
        
        # Check compatibility
        warnings_found = []
        
        if metadata.get('model_name') != model_name:
            warnings_found.append(f"Model mismatch: checkpoint={metadata.get('model_name')}, config={model_name}")
        
        if metadata.get('encoder_name') != encoder_name:
            warnings_found.append(f"Encoder mismatch: checkpoint={metadata.get('encoder_name')}, config={encoder_name}")
        
        if 'encoder_config' in metadata:
            enc_meta = metadata['encoder_config']
            
            # Check conditioning dimensions
            if enc_meta.get('seq_cond_dim') and enc_meta.get('seq_cond_dim') != encoder_config.get('seq_cond_dim'):
                warnings_found.append(
                    f"seq_cond_dim mismatch: checkpoint={enc_meta.get('seq_cond_dim')}, "
                    f"config={encoder_config.get('seq_cond_dim')}"
                )
            
            if enc_meta.get('glob_cond_dim') and enc_meta.get('glob_cond_dim') != glob_cond_dim:
                warnings_found.append(
                    f"glob_cond_dim mismatch: checkpoint={enc_meta.get('glob_cond_dim')}, "
                    f"config={glob_cond_dim}"
                )
            
            # Check encoder models
            if enc_meta.get('seq_model') != encoder_config.get('seq_model'):
                warnings_found.append(
                    f"seq_model mismatch: checkpoint={enc_meta.get('seq_model')}, "
                    f"config={encoder_config.get('seq_model')}"
                )
            
            if enc_meta.get('glob_model') != encoder_config.get('glob_model'):
                warnings_found.append(
                    f"glob_model mismatch: checkpoint={enc_meta.get('glob_model')}, "
                    f"config={encoder_config.get('glob_model')}"
                )
        
        if 'latent_stats' in metadata:
            stats = metadata['latent_stats']
            if stats.get('mean_path') != latent_mean_path:
                log.info(f"  Note: Checkpoint used different latent_mean_path: {stats.get('mean_path')}")
            if stats.get('std_path') != latent_std_path:
                log.info(f"  Note: Checkpoint used different latent_std_path: {stats.get('std_path')}")
        
        if warnings_found:
            log.warning("⚠ CONFIGURATION MISMATCHES DETECTED:")
            for warning in warnings_found:
                log.warning(f"  - {warning}")
            log.warning("Proceeding anyway, but results may be unexpected.")
        else:
            log.info("✓ Configuration matches checkpoint metadata")
        
        log.info("=" * 70)
    else:
        log.info("Note: Checkpoint does not contain metadata (old format)")
    
    # Handle different checkpoint formats
    # 1. Full training checkpoint: {'it': ..., 'weights': {...}, 'optimizer': ..., 'ema': ...}
    # Prefer EMA weights if available (better quality)
    if 'ema' in checkpoint and checkpoint['ema'] is not None:
        log.info('Detected full training checkpoint with EMA - extracting EMA weights')
        ema_state = checkpoint['ema']
        # PostHocEMA stores model weights with 'ema_model.' prefix in its state dict
        # Extract all keys that start with 'ema_model.' and strip the prefix
        ema_model_keys = {k: v for k, v in ema_state.items() if k.startswith('ema_model.')}
        if ema_model_keys:
            checkpoint = {k.replace('ema_model.', ''): v for k, v in ema_model_keys.items()}
            log.info(f'Extracted {len(checkpoint)} EMA model weights')
        else:
            log.warning('EMA state found but no ema_model. keys - falling back to regular weights')
            checkpoint = checkpoint['weights']
    elif 'weights' in checkpoint:
        log.info('Detected full training checkpoint format - extracting weights (no EMA available)')
        checkpoint = checkpoint['weights']
    
    # 2. Standalone EMA checkpoints may also have 'ema_model.' prefix - strip it
    if any(k.startswith('ema_model.') for k in checkpoint.keys()):
        log.info('Detected standalone EMA checkpoint format - stripping ema_model. prefix')
        checkpoint = {k.replace('ema_model.', ''): v for k, v in checkpoint.items() if k.startswith('ema_model.')}
    
    net.load_weights(checkpoint)
    log.info(f'Loaded weights from {model_path}')

    rng = torch.Generator(device=device)
    rng.manual_seed(seed)
    fm = FlowMatching(min_sigma=0, inference_mode='euler', num_steps=num_steps)

    # Load encoder with merged config (matching training code)
    log.info(f'Loading encoder {encoder_name} from config: {encoder_config_path}')
    
    # Create a config dict matching the training code's merged encoder config
    from omegaconf import DictConfig
    encoder_cfg_dict = DictConfig({
        'name': encoder_name,
        **encoder_config  # Merge all encoder config parameters
    })
    
    # Load audio encoder paths from encoder config (matching training code)
    if 'audio_encoders' not in encoder_configs:
        raise ValueError(f"'audio_encoders' not found in {encoder_config_path}")
    audio_encoders = encoder_configs['audio_encoders']
    vae_path = audio_encoders['vae_16k']
    bigvgan_path = audio_encoders['bigvgan_vocoder']
    
    feature_utils = FeaturesUtils(tod_vae_ckpt=vae_path,
                                  enable_conditions=True,
                                  encoder_name=encoder_name,
                                  encoder_config_path=None,  # Don't load from file
                                  encoder_config=encoder_cfg_dict,  # Pass merged config directly
                                  mode=mode,
                                  bigvgan_vocoder_ckpt=bigvgan_path,
                                  need_vae_encoder=False)
    feature_utils = feature_utils.to(device, dtype).eval()

    seq_cfg.duration = duration
    net.update_seq_lengths(seq_cfg.latent_seq_len)

    log.info(f'Evaluating on {test_set}')
    log.info(f'Output directory: {output_dir}')
    log.info(f'Number of steps: {num_steps}')
    log.info(f'CFG strength: {cfg_strength}')

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load test data
    import pandas as pd
    from fluxaudio.eval_utils import generate_fm
    import torchaudio
    import numpy as np
    import shutil
    
    # Load dataset config to get audio_path and other settings
    audio_source_dir = None
    test_tsv = None
    
    if dataset_config_path:
        dataset_config_file = Path(dataset_config_path)
        if dataset_config_file.exists():
            log.info(f'Loading dataset config from {dataset_config_file}')
            with open(dataset_config_file, 'r') as f:
                dataset_config = yaml.safe_load(f)
            
            # Get audio path from dataset config
            if 'audio_path' in dataset_config:
                audio_source_dir = Path(dataset_config['audio_path'])
            
            # Get TSV template and format it for test split
            if 'tsv_template' in dataset_config:
                test_tsv = Path(dataset_config['tsv_template'].format(split='test'))
        else:
            log.warning(f'Dataset config not found: {dataset_config_file}')
    
    
    if not test_tsv.exists():
        log.warning(f'Test TSV not found: {test_tsv}')
        log.info('Evaluation completed (no test data)')
        return
    
    # Load test prompts
    df = pd.read_csv(test_tsv, sep='\t')
    log.info(f'Loaded {len(df)} test samples from {test_tsv}')
    
    # Reference audio setup
    # Run data/scripts/song_describer/setup_test_reference_audio.py first to set up reference audio
    if gt_cache:
        gt_cache_path = Path(gt_cache)
        ref_count = len(list(gt_cache_path.glob('*.wav'))) if gt_cache_path.exists() else 0
        if ref_count > 0:
            log.info(f'Found {ref_count} reference audio files in {gt_cache_path}')
        else:
            log.warning(f'No reference audio found. Run: python data/scripts/song_describer/setup_test_reference_audio.py')
    
    # Generate audio for each test sample
    from tqdm import tqdm
    for idx, row in tqdm(df.iterrows(), total=len(df), desc='Generating'):
        prompt = row['caption'] if 'caption' in row else row['text']
        sample_id = row['id'] if 'id' in row else idx
        
        # Generate audio
        with torch.no_grad():
            audio = generate_fm(
                text=[prompt],
                negative_text=[''] if cfg_strength > 0 else None,
                feature_utils=feature_utils,
                net=net,
                fm=fm,
                rng=rng,
                cfg_strength=cfg_strength
            )
        
        # Save audio
        audio_cpu = audio.float().cpu()[0]
        output_path = output_dir / f'{sample_id}.wav'
        torchaudio.save(output_path, audio_cpu, seq_cfg.sampling_rate)
    
    log.info(f'Generated {len(df)} audio files to {output_dir}')
    
    # Compute evaluation metrics
    log.info('Computing evaluation metrics...')
    metrics = {}
    
    # Compute CLAP score (text-audio alignment) - doesn't need reference audio
    try:
        log.info('Computing CLAP score (text-audio alignment)...')
        
        # Reuse the CLAP model already loaded in feature_utils
        clap_model = feature_utils.laion_clap_model
        
        # Convert CLAP model to float32 to avoid dtype mismatch
        clap_model = clap_model.float()
        
        # Compute CLAP scores for each generated audio
        clap_scores = []
        for idx, row in tqdm(df.iterrows(), total=len(df), desc='Computing CLAP'):
            prompt = row['caption'] if 'caption' in row else row['text']
            sample_id = row['id'] if 'id' in row else idx
            audio_path = output_dir / f'{sample_id}.wav'
            
            if audio_path.exists():
                # Get audio and text embeddings
                audio_embed = clap_model.get_audio_embedding_from_filelist([str(audio_path)], use_tensor=True)
                text_embed = clap_model.get_text_embedding([prompt], use_tensor=True)
                
                # Compute cosine similarity
                similarity = torch.nn.functional.cosine_similarity(audio_embed, text_embed, dim=-1)
                clap_scores.append(similarity.item())
        
        if len(clap_scores) > 0:
            metrics['clap_score'] = float(np.mean(clap_scores))
            log.info(f'CLAP Score: {metrics["clap_score"]:.4f}')
        else:
            log.warning('No CLAP scores computed (no audio files found)')
        
    except Exception as e:
        log.warning(f'Failed to compute CLAP score: {e}')
        import traceback
        log.warning(traceback.format_exc())
    
    # Compute FAD if reference audio exists
    if gt_cache and Path(gt_cache).exists():
        ref_files = list(Path(gt_cache).glob('*.wav')) + list(Path(gt_cache).glob('*.mp3'))
        if len(ref_files) > 0:
            log.info(f'Found {len(ref_files)} reference audio files, computing FAD...')
            try:
                from av_bench.metrics.fad import compute_fd
                from av_bench.extraction_models import VGGish
                import librosa
                
                # Get lists of generated and reference audio files
                gen_files = sorted([str(f) for f in output_dir.glob('*.wav')])
                ref_files = sorted([str(f) for f in Path(gt_cache).glob('*.wav')])
                
                log.info(f'Computing FAD between {len(gen_files)} generated and {len(ref_files)} reference files...')
                
                # Initialize VGGish model (postprocess=False as required by av_bench)
                vggish_model = VGGish(device=device, postprocess=False)
                
                # Extract embeddings for generated audio
                log.info('Extracting embeddings for generated audio...')
                gen_embds = []
                for audio_file in tqdm(gen_files, desc='Gen embeddings'):
                    audio, sr = librosa.load(audio_file, sr=16000, mono=True)
                    # VGGish expects 2D tensor: (batch, samples)
                    audio_2d = audio.reshape(1, -1)
                    audio_tensor = torch.from_numpy(audio_2d).to(device)
                    embd = vggish_model(audio_tensor, sr)
                    # VGGish returns (batch, num_frames, 128), squeeze batch and get (num_frames, 128)
                    embd_np = embd.squeeze(0).cpu().numpy()
                    gen_embds.append(embd_np)
                # Concatenate all embeddings from all files along frame axis
                gen_embds = np.concatenate(gen_embds, axis=0)
                
                # Extract embeddings for reference audio  
                log.info('Extracting embeddings for reference audio...')
                ref_embds = []
                for audio_file in tqdm(ref_files, desc='Ref embeddings'):
                    audio, sr = librosa.load(audio_file, sr=16000, mono=True)
                    # VGGish expects 2D tensor: (batch, samples)
                    audio_2d = audio.reshape(1, -1)
                    audio_tensor = torch.from_numpy(audio_2d).to(device)
                    embd = vggish_model(audio_tensor, sr)
                    # VGGish returns (batch, num_frames, 128), squeeze batch and get (num_frames, 128)
                    embd_np = embd.squeeze(0).cpu().numpy()
                    ref_embds.append(embd_np)
                # Concatenate all embeddings from all files along frame axis
                ref_embds = np.concatenate(ref_embds, axis=0)
                
                # Compute FAD score
                fad_score = compute_fd(ref_embds, gen_embds)
                
                metrics['fad'] = float(fad_score)
                log.info(f'FAD: {metrics["fad"]:.4f}')
                
            except Exception as e:
                log.warning(f'Failed to compute FAD: {e}')
                import traceback
                log.warning(traceback.format_exc())
        else:
            log.warning(f'No reference audio files found in {gt_cache}, skipping FAD')
    
    # Display and save metrics
    if metrics:
        log.info('=' * 60)
        log.info('EVALUATION METRICS:')
        log.info('=' * 60)
        for metric_name, metric_value in metrics.items():
            log.info(f'{metric_name}: {metric_value:.4f}')
        log.info('=' * 60)
        
        # Save metrics to file
        import json
        metrics_file = output_dir / 'metrics.json'
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2)
        log.info(f'Saved metrics to {metrics_file}')
    else:
        log.warning('No metrics computed')
    
    log.info('Evaluation completed')


if __name__ == '__main__':
    main()
