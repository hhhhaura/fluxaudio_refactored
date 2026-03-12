import logging
from dataclasses import dataclass
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from fluxaudio.ext.rotary_embeddings import compute_rope_rotations
from fluxaudio.model.embeddings import TimestepEmbedder
from fluxaudio.model.low_level import MLP, ChannelLastConv1d, ConvMLP
from fluxaudio.model.transformer_layers import (FinalBlock, JointBlock, MMDitSingleBlock)

log = logging.getLogger()


@dataclass
class PreprocessedConditions:
    text_f: torch.Tensor
    text_f_c: torch.Tensor


class FluxAudio(nn.Module):
    # Flux style latent transformer for TTA, single time step embedding

    def __init__(self,
                 *,
                 latent_dim: int,
                 seq_cond_dim: int,
                 glob_cond_dim: int, 
                 hidden_dim: int,
                 depth: int,
                 fused_depth: int,
                 num_heads: int,
                 mlp_ratio: float = 4.0,
                 latent_seq_len: int,
                 seq_cond_seq_len: int = 77,
                 latent_mean: Optional[torch.Tensor] = None,
                 latent_std: Optional[torch.Tensor] = None,
                 empty_seq_cond: Optional[torch.Tensor] = None,
                 empty_glob_cond: Optional[torch.Tensor] = None,
                 use_rope: bool = False,
                 enable_repa: bool = False,
                 repa_dim: int = 512) -> None:
        super().__init__()

        self.latent_dim = latent_dim
        self._latent_seq_len = latent_seq_len
        self._seq_cond_seq_len = seq_cond_seq_len
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.use_rope = use_rope
        self.enable_repa = enable_repa
        self.repa_dim = repa_dim
        self.mm_depth = depth - fused_depth

        self.audio_input_proj = nn.Sequential(
            ChannelLastConv1d(latent_dim, hidden_dim, kernel_size=7, padding=3),
            nn.SELU(),
            ConvMLP(hidden_dim, hidden_dim * 4, kernel_size=7, padding=3),
        )

        self.seq_cond_input_proj = nn.Sequential(
            nn.Linear(seq_cond_dim, hidden_dim),
            MLP(hidden_dim, hidden_dim * 4),
        )

        self.glob_cond_proj = nn.Sequential(
            nn.Linear(glob_cond_dim, hidden_dim),
            MLP(hidden_dim, hidden_dim*4)
        )

        self.final_layer = FinalBlock(hidden_dim, latent_dim)  

        self.t_embed = TimestepEmbedder(hidden_dim,
                                        frequency_embedding_size=256,
                                        max_period=10000)
        
        self.joint_blocks = nn.ModuleList([
            JointBlock(hidden_dim,
                         num_heads,
                         mlp_ratio=mlp_ratio,
                         pre_only=(i == depth - fused_depth - 1)) for i in range(depth - fused_depth)
        ])

        self.fused_blocks = nn.ModuleList([
            MMDitSingleBlock(hidden_dim, num_heads, mlp_ratio=mlp_ratio, kernel_size=3, padding=1)
            for i in range(fused_depth)
        ])

        if latent_mean is None:
            assert latent_std is None
            latent_mean = torch.ones(latent_dim).view(1, 1, -1).fill_(float('nan'))
            latent_std = torch.ones(latent_dim).view(1, 1, -1).fill_(float('nan'))
        else:
            assert latent_std is not None
            assert latent_mean.numel() == latent_dim, f'{latent_mean.numel()=} != {latent_dim=}'

        if empty_seq_cond is None:
            empty_seq_cond = torch.zeros((seq_cond_seq_len, seq_cond_dim))
        if empty_glob_cond is None: 
            empty_glob_cond = torch.zeros((glob_cond_dim))

        assert empty_seq_cond.shape[-1] == seq_cond_dim, f'{empty_seq_cond.shape[-1]} == {seq_cond_dim}'
        assert empty_glob_cond.shape[-1] == glob_cond_dim, f'{empty_glob_cond.shape[-1]} == {glob_cond_dim}'

        self.latent_mean = nn.Parameter(latent_mean.view(1, 1, -1).float(), requires_grad=False)
        self.latent_std = nn.Parameter(latent_std.view(1, 1, -1).float(), requires_grad=False)

        self.empty_seq_cond = nn.Parameter(empty_seq_cond.float(), requires_grad=False) 
        self.empty_glob_cond = nn.Parameter(empty_glob_cond.float(), requires_grad=False)

        # REPA projection head: z_s = Linear(SiLU(Linear(h_s)))
        if self.enable_repa:
            self.repa_proj = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, repa_dim)
            )
            log.info(f"Network: REPA enabled with projection dim={repa_dim}")
        else:
            self.repa_proj = None
            log.info("Network: REPA disabled")

        self.initialize_weights()
        if self.use_rope: 
            log.info("Network: Enabling RoPE embeddings")
            self.initialize_rotations()
        else: 
            log.info("Network: RoPE embedding disabled")
            self.latent_rot = None
            self.seq_cond_rot = None  

    def initialize_rotations(self):
        base_freq = 1.0
        latent_rot = compute_rope_rotations(self._latent_seq_len,
                                            self.hidden_dim // self.num_heads,
                                            10000,
                                            freq_scaling=base_freq,
                                            device=self.device)
        seq_cond_rot = compute_rope_rotations(self._seq_cond_seq_len,
                                          self.hidden_dim // self.num_heads,
                                          10000,
                                          freq_scaling=base_freq, 
                                          device=self.device)

        self.register_buffer('latent_rot', latent_rot, persistent=False)
        self.register_buffer('seq_cond_rot', seq_cond_rot, persistent=False)

    def update_seq_lengths(self, latent_seq_len: int) -> None: 
        self._latent_seq_len = latent_seq_len
        if self.use_rope: 
            self.initialize_rotations()

    def initialize_weights(self):

        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        nn.init.normal_(self.t_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embed.mlp[2].weight, std=0.02)

        for block in self.joint_blocks:
            nn.init.constant_(block.latent_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.latent_block.adaLN_modulation[-1].bias, 0)
            nn.init.constant_(block.text_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.text_block.adaLN_modulation[-1].bias, 0)
        for block in self.fused_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.conv.weight, 0)
        nn.init.constant_(self.final_layer.conv.bias, 0)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return x.sub_(self.latent_mean).div_(self.latent_std)

    def unnormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x.mul_(self.latent_std).add_(self.latent_mean)

    def preprocess_conditions(self, seq_cond: torch.Tensor, glob_cond: torch.Tensor) -> PreprocessedConditions:  
        assert seq_cond.shape[1] == self._seq_cond_seq_len, f'{seq_cond.shape=} {self._seq_cond_seq_len=}'

        bs = seq_cond.shape[0]

        glob_cond = self.glob_cond_proj(glob_cond)
        seq_cond = self.seq_cond_input_proj(seq_cond)

        return PreprocessedConditions(text_f=seq_cond,
                                        text_f_c=glob_cond)

    def extract_repa_embedding(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Extract REPA reward embedding from hidden states.
        Args:
            hidden_states: [B, L, D] hidden states from transformer
        Returns:
            z_s: [B, repa_dim] REPA embedding (mean pooled over sequence)
        """
        if not self.enable_repa:
            raise RuntimeError("REPA is not enabled for this model")
        # Mean pool over sequence dimension
        h_s = hidden_states.mean(dim=1)  # [B, D]
        z_s = self.repa_proj(h_s)  # [B, repa_dim]
        return z_s

    def predict_flow(self, latent: torch.Tensor, t: torch.Tensor,
                     conditions: PreprocessedConditions, return_repa: bool = False):
        assert latent.shape[1] == self._latent_seq_len, f'{latent.shape=} {self._latent_seq_len=}'

        text_f = conditions.text_f
        text_f_c = conditions.text_f_c

        latent = self.audio_input_proj(latent)

        global_c = self.t_embed(t).unsqueeze(1) + text_f_c.unsqueeze(1)

        extended_c = global_c

        for block in self.joint_blocks:
            latent, text_f = block(latent, text_f, global_c, extended_c, self.latent_rot, self.seq_cond_rot)

        for block in self.fused_blocks:
            latent = block(latent, extended_c, self.latent_rot)

        # Extract REPA embedding before final layer if requested
        if return_repa and self.enable_repa:
            z_s = self.extract_repa_embedding(latent)
            flow = self.final_layer(latent, extended_c)
            return flow, z_s
        else:
            flow = self.final_layer(latent, extended_c)
            return flow

    def forward(self, latent: torch.Tensor, text_f: torch.Tensor, text_f_c: torch.Tensor, t: torch.Tensor, return_repa: bool = False):
        conditions = self.preprocess_conditions(text_f, text_f_c)
        return self.predict_flow(latent, t, conditions, return_repa=return_repa)

    def get_empty_string_sequence(self, bs: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.empty_seq_cond.unsqueeze(0).expand(bs, -1, -1), \
            self.empty_glob_cond.unsqueeze(0).expand(bs, -1)

    def get_empty_conditions(
            self,
            bs: int,
            *,
            negative_text_features: Optional[torch.Tensor] = None) -> PreprocessedConditions:
        if negative_text_features is not None:  
            empty_seq_cond, empty_glob_cond = negative_text_features  
        else:
            empty_seq_cond, empty_glob_cond = self.get_empty_string_sequence(1)

        conditions = self.preprocess_conditions(empty_seq_cond,
                                                empty_glob_cond)
        
        if negative_text_features is None:
            conditions.text_f = conditions.text_f.expand(bs, -1, -1)
            
            conditions.text_f_c = conditions.text_f_c.expand(bs, -1)

        return conditions

    def ode_wrapper(self, t: torch.Tensor, latent: torch.Tensor, conditions: PreprocessedConditions,
                    empty_conditions: PreprocessedConditions, cfg_strength: float) -> torch.Tensor:
        t = t * torch.ones(len(latent), device=latent.device, dtype=latent.dtype)

        if cfg_strength < 1.0:
            return self.predict_flow(latent, t, conditions)
        else:
            return (cfg_strength * self.predict_flow(latent, t, conditions) +
                    (1 - cfg_strength) * self.predict_flow(latent, t, empty_conditions))

    def load_weights(self, src_dict) -> None:
        # Remove non-persistent buffers that shouldn't be loaded
        if 't_embed.freqs' in src_dict:
            del src_dict['t_embed.freqs']
        if 'latent_rot' in src_dict:
            del src_dict['latent_rot']
        if 'text_rot' in src_dict:
            del src_dict['text_rot']

        # Handle legacy checkpoints: convert old naming to new naming
        if 'empty_string_feat' in src_dict:
            if 'empty_seq_cond' not in src_dict:
                src_dict['empty_seq_cond'] = src_dict['empty_string_feat']
            del src_dict['empty_string_feat']
        
        if 'empty_string_feat_c' in src_dict:
            if 'empty_glob_cond' not in src_dict:
                src_dict['empty_glob_cond'] = src_dict['empty_string_feat_c']
            del src_dict['empty_string_feat_c']
        
        # Remove empty conditioning features from checkpoint - they should be set during model init
        if 'empty_seq_cond' in src_dict:
            del src_dict['empty_seq_cond']
        if 'empty_glob_cond' in src_dict:
            del src_dict['empty_glob_cond']
        
        # Also remove latent_mean and latent_std - they should be set during model init
        if 'latent_mean' in src_dict:
            del src_dict['latent_mean']
        if 'latent_std' in src_dict:
            del src_dict['latent_std']
        
        self.load_state_dict(src_dict, strict=False)

    @property
    def device(self) -> torch.device:
        return self.latent_mean.device

    @property
    def latent_seq_len(self) -> int:
        return self._latent_seq_len


def load_model_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load model configurations from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / 'config' / 'models' / 'models.yaml'
    
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def get_flux_audio(name: str, config_path: Optional[str] = None, **kwargs) -> FluxAudio:
    """Create FluxAudio model from config.
    
    Args:
        name: Model name (e.g., 'fluxaudio_s')
        config_path: Optional path to models.yaml config file (if None, uses kwargs only)
        **kwargs: Override any config parameters
    
    Returns:
        FluxAudio model instance
    """
    # If config_path is provided, load from file
    if config_path is not None:
        configs = load_model_config(config_path)
        
        if name not in configs:
            raise ValueError(f'Unknown model name: {name}. Available models: {list(configs.keys())}')
        
        model_config = configs[name].copy()
        model_config.update(kwargs)
    else:
        # Use kwargs directly (config already merged in train.py)
        model_config = kwargs
    
    log.info(f"Creating model '{name}' with config: {model_config}")
    return FluxAudio(**model_config)


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,  
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler()          
        ]
    )

    network: FluxAudio = get_flux_audio('fluxaudio_s', 
                                        use_rope=False, 
                                        text_c_dim=512)

    x = torch.randn(256, 312, 20)
    print(x.shape)
    print('Finish')
