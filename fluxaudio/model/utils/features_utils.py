from typing import Literal, Optional, Dict, Any
from pathlib import Path

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from einops import rearrange
from open_clip import create_model_from_pretrained
from torchvision.transforms import Normalize
from transformers import T5EncoderModel, AutoTokenizer

from fluxaudio.ext.autoencoder import AutoEncoderModule
from fluxaudio.ext.mel_converter import get_mel_converter
from fluxaudio.model.utils.distributions import DiagonalGaussianDistribution
import laion_clap
import logging


def load_encoder_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load encoder configurations from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent.parent / 'config' / 'encoders' / 'encoders.yaml'
    
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def patch_clip(clip_model):
    # a hack to make it output last hidden states
    # https://github.com/mlfoundations/open_clip/blob/fc5a37b72d705f760ebbc7915b84729816ed471f/src/open_clip/model.py#L269
    def new_encode_text(self, text, normalize: bool = False):
        cast_dtype = self.transformer.get_cast_dtype()

        x = self.token_embedding(text).to(cast_dtype)  # [batch_size, n_ctx, d_model]

        x = x + self.positional_embedding.to(cast_dtype)
        x = self.transformer(x, attn_mask=self.attn_mask)
        x = self.ln_final(x)  # [batch_size, n_ctx, transformer.width]
        return F.normalize(x, dim=-1) if normalize else x

    clip_model.encode_text = new_encode_text.__get__(clip_model)
    return clip_model


class FeaturesUtils(nn.Module):

    def __init__(
        self,
        *,
        tod_vae_ckpt: Optional[str] = None,
        bigvgan_vocoder_ckpt: Optional[str] = None,
        enable_conditions: bool = True,
        encoder_name=Literal['clip', 't5', 't5_clap', 't5_clap_cat'], 
        mode=Literal['16k', '44k'],
        need_vae_encoder: bool = True,
        encoder_config_path: Optional[str] = None,
        encoder_config: Optional[dict] = None,  # NEW: Accept merged config directly
    ):
        super().__init__()
        
        # Use provided encoder_config if available, otherwise load from file
        if encoder_config is not None:
            # Config already merged, use it directly
            self.encoder_configs = {'cond_encoder_sets': {encoder_name: dict(encoder_config)}}
        else:
            # Fallback to loading from file (for backward compatibility)
            self.encoder_configs = load_encoder_config(encoder_config_path)
        
        if enable_conditions:
            self.encoder_name = encoder_name
            
            # Support both old 'encoders' and new 'cond_encoder_sets' keys for backward compatibility
            encoder_dict_key = 'cond_encoder_sets' if 'cond_encoder_sets' in self.encoder_configs else 'encoders'
            
            if encoder_name not in self.encoder_configs[encoder_dict_key]:
                available = list(self.encoder_configs[encoder_dict_key].keys())
                raise ValueError(f"Encoder {encoder_name} is not allowed, select from {available}")
            
            encoder_cfg = self.encoder_configs[encoder_dict_key][encoder_name].copy()
            
            # Backward compatibility: map old names to new unified names
            if 'pretrained_model' in encoder_cfg and 'seq_model' not in encoder_cfg:
                encoder_cfg['seq_model'] = encoder_cfg['pretrained_model']
            if 'clap_model' in encoder_cfg and 'glob_model' not in encoder_cfg:
                encoder_cfg['glob_model'] = encoder_cfg['clap_model']
            if 'clap_checkpoint' in encoder_cfg and 'glob_checkpoint' not in encoder_cfg:
                encoder_cfg['glob_checkpoint'] = encoder_cfg['clap_checkpoint']
            if 'clap_enable_fusion' in encoder_cfg and 'glob_enable_fusion' not in encoder_cfg:
                encoder_cfg['glob_enable_fusion'] = encoder_cfg['clap_enable_fusion']
            
            if encoder_name == 'clip': 
                logging.info(f"FeatureUtils: Loading CLIP from {encoder_cfg['seq_model']}")
                self.text_encoder = create_model_from_pretrained(encoder_cfg['seq_model'],
                                                            return_transform=False)
                self.clip_preprocess = Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                                std=[0.26862954, 0.26130258, 0.27577711])
                self.text_encoder = patch_clip(self.text_encoder)
                self.tokenizer = open_clip.get_tokenizer(encoder_cfg['tokenizer'])
                
            elif encoder_name == 't5': 
                logging.info(f"FeatureUtils: Loading T5 from {encoder_cfg['seq_model']}")
                self.tokenizer = AutoTokenizer.from_pretrained(encoder_cfg['seq_model'])
                self.text_encoder = T5EncoderModel.from_pretrained(encoder_cfg['seq_model']).eval()

            elif encoder_name == 't5_clap' or encoder_name == 't5_clap_cat':
                logging.info(f"FeatureUtils: Loading T5 from {encoder_cfg['seq_model']}")
                self.tokenizer = AutoTokenizer.from_pretrained(encoder_cfg['seq_model'])
                self.text_encoder = T5EncoderModel.from_pretrained(encoder_cfg['seq_model']).eval()
                
                logging.info(f"FeatureUtils: Loading CLAP model {encoder_cfg['glob_model']}")
                self.laion_clap_model = laion_clap.CLAP_Module(
                    enable_fusion=encoder_cfg['glob_enable_fusion'], 
                    amodel=encoder_cfg['glob_model']
                ).eval()
                
                self._clap_ckpt_path = encoder_cfg['glob_checkpoint']
                logging.info(f"FeatureUtils: Loading CLAP checkpoint from {self._clap_ckpt_path}")
                self.laion_clap_model.load_ckpt(self._clap_ckpt_path, verbose=False)

        else:
            self.text_encoder = None
            self.tokenizer = None

        if tod_vae_ckpt is not None:
            self.mel_converter = get_mel_converter(mode)
            self.tod = AutoEncoderModule(vae_ckpt_path=tod_vae_ckpt,
                                         vocoder_ckpt_path=bigvgan_vocoder_ckpt,
                                         mode=mode,
                                         need_vae_encoder=need_vae_encoder)
        else:
            self.tod = None

    def compile(self):
        if self.text_encoder is not None:
            self.text_encoder.encode_text = torch.compile(self.text_encoder.encode_text)  # ONLY for CLIP text encoder
        self.decode = torch.compile(self.decode)
        self.vocode = torch.compile(self.vocode)

    def train(self, mode: bool) -> None:
        return super().train(False)

    @torch.inference_mode()
    def encode_text(self, text: list[str]) -> torch.Tensor:
        assert self.text_encoder is not None, 'Text encoder is not loaded'
        assert self.tokenizer is not None, 'Tokenizer is not loaded'
        # x: (B, L)
        if self.encoder_name == 'clip': 
            tokens = self.tokenizer(text).to(self.device)
            text_features = self.text_encoder.encode_text(tokens, normalize=True)
        elif self.encoder_name == 't5': 
            tokens = self.tokenizer(
                text, 
                max_length=77, 
                padding="max_length", 
                truncation=True, 
                return_tensors="pt"
            )
            input_ids, attention_mask = tokens.input_ids.cuda(), tokens.attention_mask.cuda()
            text_features = self.text_encoder(
                input_ids=input_ids, 
                attention_mask=attention_mask
            )[0]
            text_features_c = text_features.mean(dim=1)
        elif self.encoder_name == 't5_clap' or self.encoder_name == 't5_clap_cat': 
            tokens = self.tokenizer(
                text, 
                max_length=77, 
                padding="max_length", 
                truncation=True, 
                return_tensors="pt"
            )
            input_ids, attention_mask = tokens.input_ids.cuda(), tokens.attention_mask.cuda()
            text_features = self.text_encoder(
                input_ids=input_ids, 
                attention_mask=attention_mask
            )[0]
            text_features_c = self.laion_clap_model.get_text_embedding(text, use_tensor=True)
            
            if self.encoder_name == 't5_clap_cat': 
                text_features_c = torch.cat([text_features.mean(dim=-2), text_features_c], dim=-1)
        return text_features, text_features_c

    @torch.inference_mode()
    def encode_audio(self, x) -> DiagonalGaussianDistribution:
        assert self.tod is not None, 'VAE is not loaded'
        # x: (B * L)
        mel = self.mel_converter(x)
        dist = self.tod.encode(mel)

        return dist

    @torch.inference_mode()
    def vocode(self, mel: torch.Tensor) -> torch.Tensor:
        assert self.tod is not None, 'VAE is not loaded'
        return self.tod.vocode(mel)

    @torch.inference_mode()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        assert self.tod is not None, 'VAE is not loaded'
        return self.tod.decode(z.transpose(1, 2))

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype


if __name__ == '__main__': 
    encoder_configs = load_encoder_config()
    print("Available encoders:", list(encoder_configs['encoders'].keys()))
    print("\nEncoder configurations:")
    for name, cfg in encoder_configs['encoders'].items():
        print(f"  {name}: {cfg}")
