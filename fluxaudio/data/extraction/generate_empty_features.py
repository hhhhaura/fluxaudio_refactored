#!/usr/bin/env python3
"""
Generate empty string features using FeaturesUtils.
This creates the necessary empty string embeddings for classifier-free guidance.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import logging

import torch
from fluxaudio.model.utils.features_utils import FeaturesUtils

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger()


def generate_empty_features(encoder_name: str, encoder_config_path: str, output_dir: str = 'weights'):
    """Generate empty string features for the specified encoder."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    log.info(f"Loading encoder: {encoder_name}")
    
    # Initialize FeaturesUtils with the encoder
    feature_utils = FeaturesUtils(
        tod_vae_ckpt=None,
        enable_conditions=True,
        encoder_name=encoder_name,
        encoder_config_path=encoder_config_path,
        mode='16k',
        need_vae_encoder=False
    )
    
    if torch.cuda.is_available():
        feature_utils = feature_utils.cuda()
        device = 'cuda'
    else:
        device = 'cpu'
    
    log.info(f"Generating empty string features on {device}...")
    
    # Generate empty string features
    empty_text = [""]
    
    with torch.no_grad():
        text_features, text_features_c = feature_utils.encode_text(empty_text)
        text_features = text_features.cpu()
        text_features_c = text_features_c.cpu()
    
    log.info(f"Empty string text_features shape: {text_features.shape}")
    log.info(f"Empty string text_features_c shape: {text_features_c.shape}")
    
    # Save features based on encoder type
    if encoder_name == 'clip':
        feat_path = output_dir / 'empty_string.pth'
        torch.save([text_features], feat_path)
        log.info(f"Saved CLIP features to {feat_path}")
        
    elif encoder_name == 't5':
        feat_path = output_dir / 'empty_string_t5.pth'
        feat_c_path = output_dir / 'empty_string_t5_c.pth'
        torch.save([text_features], feat_path)
        torch.save([text_features_c], feat_c_path)
        log.info(f"Saved T5 features to {feat_path}")
        log.info(f"Saved T5 pooled features to {feat_c_path}")
        
    elif encoder_name in ['t5_clap', 't5_clap_cat']:
        # For t5_clap, we need both T5 and CLAP features
        # text_features is from T5, text_features_c is from CLAP (or concatenated)
        feat_path = output_dir / 'empty_string_t5.pth'
        
        # For t5_clap, text_features_c is just CLAP embedding
        # For t5_clap_cat, text_features_c is concatenated [T5_pooled, CLAP]
        if encoder_name == 't5_clap':
            clap_c_path = output_dir / 'empty_string_clap_c.pth'
            torch.save([text_features], feat_path)
            torch.save([text_features_c], clap_c_path)
            log.info(f"Saved T5 features to {feat_path}")
            log.info(f"Saved CLAP features to {clap_c_path}")
        else:  # t5_clap_cat
            # Need to extract CLAP part from concatenated features
            # text_features_c shape should be [1, 1536] = [1, 1024+512]
            clap_c = text_features_c[:, 1024:]  # Extract CLAP part
            clap_c_path = output_dir / 'empty_string_clap_c.pth'
            torch.save([text_features], feat_path)
            torch.save([clap_c], clap_c_path)
            log.info(f"Saved T5 features to {feat_path}")
            log.info(f"Saved CLAP features (extracted) to {clap_c_path}")
    
    return text_features, text_features_c


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate empty string features')
    parser.add_argument('--encoder', type=str, default='t5_clap',
                        choices=['clip', 't5', 't5_clap', 't5_clap_cat'],
                        help='Encoder type')
    parser.add_argument('--encoder_config', type=str, default='config/encoders/encoders.yaml',
                        help='Path to encoder config file')
    parser.add_argument('--output_dir', type=str, default='weights',
                        help='Directory to save generated features')
    
    args = parser.parse_args()
    
    log.info("=" * 60)
    log.info(f"Generating empty string features for {args.encoder}")
    log.info("=" * 60)
    
    generate_empty_features(args.encoder, args.encoder_config, args.output_dir)
    
    log.info("\n" + "=" * 60)
    log.info("Done! Empty string features generated successfully.")
    log.info("=" * 60)
