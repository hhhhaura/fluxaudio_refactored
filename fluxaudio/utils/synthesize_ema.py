from typing import Optional

from nitrous_ema import PostHocEMA
from omegaconf import DictConfig

from fluxaudio.model.networks import get_flux_audio


def synthesize_ema(cfg: DictConfig, sigma: float, step: Optional[int]):
    # Build model kwargs from merged config
    model_kwargs = {}
    
    # Add model architecture parameters from cfg.model
    for key in ['latent_dim', 'hidden_dim', 'depth', 'fused_depth', 
                'num_heads', 'mlp_ratio', 'latent_seq_len', 'use_rope']:
        if hasattr(cfg.model, key):
            model_kwargs[key] = getattr(cfg.model, key)
    
    # Add conditioning dimensions from cfg.data_dim (merged from encoder config in train.py)
    for key in ['seq_cond_dim', 'seq_cond_seq_len', 'glob_cond_dim']:
        if hasattr(cfg.data_dim, key):
            model_kwargs[key] = getattr(cfg.data_dim, key)
    
    if not cfg.get('use_repa', False): 
        # Use merged config instead of loading from file
        vae = get_flux_audio(cfg.model.name, config_path=None, **model_kwargs)  
    else: 
        model_kwargs.update({
            'repa_layer': cfg.repa_layer,
            'z_dim': cfg.z_dim,
            'z_len': cfg.z_len,
            'ufo_objective': cfg.ufo_objective,
            'proj_version': cfg.repa_version
        })
        vae = get_flux_audio(cfg.model.name, config_path=None, **model_kwargs)
    emas = PostHocEMA(vae,
                      sigma_rels=cfg.ema.sigma_rels,
                      update_every=cfg.ema.update_every,
                      checkpoint_every_num_steps=cfg.ema.checkpoint_every,
                      checkpoint_folder=cfg.ema.checkpoint_folder)

    synthesized_ema = emas.synthesize_ema_model(sigma_rel=sigma, step=step, device='cpu')
    state_dict = synthesized_ema.ema_model.state_dict()
    return state_dict
