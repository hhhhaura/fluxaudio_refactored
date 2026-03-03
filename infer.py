import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import logging
import os
from argparse import ArgumentParser
from pathlib import Path
import torch
import torchaudio
import yaml
from fluxaudio.eval_utils import (ModelConfig, all_model_cfg, generate_fm, setup_eval_logging)
from fluxaudio.model.flow_matching import FlowMatching
from fluxaudio.model.networks import FluxAudio, get_flux_audio
from fluxaudio.model.utils.features_utils import FeaturesUtils

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# VRAM reservation: Set environment variable for PyTorch memory allocator
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512,expandable_segments:False'

from tqdm import tqdm
log = logging.getLogger()


@torch.inference_mode()
def main():
    setup_eval_logging()

    parser = ArgumentParser(description='FluxAudio Inference - Configuration via YAML only')
    
    # Only accept config file location - all other parameters come from YAML
    parser.add_argument('--config-path', type=str, required=True,
                        help='Path to config directory (e.g., config)')
    parser.add_argument('--config-name', type=str, required=True,
                        help='Config file name (e.g., infer_fluxaudio_s_t5clap.yaml)')
    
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
    max_token_length = config['encoder'].get('max_token_length', 128)  # Default to 128 if not specified
    
    # Generation parameters
    if 'generation' not in config:
        raise ValueError('Config file must contain "generation" section')
    prompt = config['generation']['prompt']
    negative_prompt = config['generation'].get('negative_prompt', '')
    duration = config['generation']['duration']
    cfg_strength = config['generation']['cfg_strength']
    num_steps = config['generation']['num_steps']
    seed = config['generation']['seed']
    
    # Latent statistics
    if 'latent_mean_path' not in config or 'latent_std_path' not in config:
        raise ValueError('Config file must contain "latent_mean_path" and "latent_std_path"')
    latent_mean_path = config['latent_mean_path']
    latent_std_path = config['latent_std_path']
    
    # Output settings
    output_dir = Path(config.get('output_dir', './output'))
    full_precision = config.get('full_precision', False)
    debug = config.get('debug', False)
    vram_reserve_ratio = config.get('vram_reserve_ratio', 0.0)

    if debug: 
        import debugpy
        debugpy.listen(6666) 
        print("Waiting for debugger attach (rank 0)...")
        debugpy.wait_for_client()  
    
    # Load model config from YAML instead of hardcoded dict
    if model_name in all_model_cfg:
        model: ModelConfig = all_model_cfg[model_name]
        seq_cfg = model.seq_cfg
    else:
        log.warning(f'Model {model_name} not in all_model_cfg, using default seq_cfg')
        from fluxaudio.model.sequence_config import CONFIG_16K
        seq_cfg = CONFIG_16K  

    output_dir = output_dir.expanduser()

    device = 'cpu'
    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        log.warning('CUDA/MPS are not available, running on CPU')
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
    
    log.info(f'Loading empty string seq_cond from {seq_cond_path}')
    empty_seq_cond = torch.load(seq_cond_path, weights_only=True)[0].squeeze(0)
    
    if glob_cond_path is not None:
        log.info(f'Loading empty string glob_cond from {glob_cond_path}')
        empty_glob_cond = torch.load(glob_cond_path, weights_only=True)[0].squeeze(0)
    else:
        empty_glob_cond = None
        log.info('No global conditioning for this encoder')
    
    # Get glob_cond_dim from encoder config if not already set
    glob_cond_dim = encoder_config.get('glob_cond_dim', 512)
    seq_cond_dim = encoder_config.get('seq_cond_dim', 1024)
    seq_cond_seq_len = encoder_config.get('seq_cond_seq_len', 77)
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
    for key in ['latent_dim', 'hidden_dim', 'depth', 'fused_depth', 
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

    # Load feature utils with merged encoder config (matching training code)
    log.info(f'Loading encoder {encoder_name} from config: {encoder_config_path}')
    vae_path = model.vae_path if model_name in all_model_cfg else './weights/v1-16.pth'
    vocoder_path = model.bigvgan_16k_path if model_name in all_model_cfg else './weights/best_netG.pt'
    mode = model.mode if model_name in all_model_cfg else '16k'
    
    # Create a config dict matching the training code's merged encoder config
    from omegaconf import DictConfig
    encoder_cfg_dict = DictConfig({
        'name': encoder_name,
        **encoder_config  # Merge all encoder config parameters
    })
    
    feature_utils = FeaturesUtils(tod_vae_ckpt=vae_path,
                                  enable_conditions=True,
                                  encoder_name=encoder_name,
                                  encoder_config_path=None,  # Don't load from file
                                  encoder_config=encoder_cfg_dict,  # Pass merged config directly
                                  mode=mode,
                                  bigvgan_vocoder_ckpt=vocoder_path,
                                  need_vae_encoder=False,
                                  max_token_length=max_token_length)
    feature_utils = feature_utils.to(device, dtype).eval()

    seq_cfg.duration = duration
    net.update_seq_lengths(seq_cfg.latent_seq_len)
    prompts: str = [prompt]

    for prompt in tqdm(prompts): 
        log.info(f'Prompt: {prompt}')
        log.info(f'Negative prompt: {negative_prompt}')
        audios = generate_fm([prompt],
                              negative_text=[negative_prompt],
                              feature_utils=feature_utils,
                              net=net,
                              fm=fm,
                              rng=rng,
                              cfg_strength=cfg_strength)
        audio = audios.float().cpu()[0]
        safe_filename = prompt.replace(' ', '_').replace('/', '_').replace('.', '')[:50]
        save_path = output_dir / f'{safe_filename}--numsteps{num_steps}--seed{seed}.wav'
        torchaudio.save(save_path, audio, seq_cfg.sampling_rate)

        log.info(f'Audio saved to {save_path}')
    log.info('Memory usage: %.2f GB', torch.cuda.max_memory_allocated() / (2**30))


if __name__ == '__main__':
    main()
