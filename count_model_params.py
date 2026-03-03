#!/usr/bin/env python3
"""
Count model parameters for FluxAudio models.
Usage: python count_model_params.py [--model fluxaudio_s] [--config path/to/config.yaml]
"""

import argparse
import torch
import yaml
from pathlib import Path
from fluxaudio.model.networks import get_flux_audio


def count_parameters(model):
    """Count total and trainable parameters in a model."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': non_trainable_params
    }


def count_parameters_by_layer(model):
    """Count parameters for each layer/module in the model."""
    layer_params = {}
    
    for name, param in model.named_parameters():
        # Get the top-level module name
        module_name = name.split('.')[0] if '.' in name else name
        
        if module_name not in layer_params:
            layer_params[module_name] = 0
        
        layer_params[module_name] += param.numel()
    
    return layer_params


def format_number(num):
    """Format large numbers with commas and in millions."""
    return f"{num:,} ({num/1e6:.2f}M)"


def main():
    parser = argparse.ArgumentParser(description='Count FluxAudio model parameters')
    parser.add_argument('--model', type=str, default='fluxaudio_s',
                       help='Model name (default: fluxaudio_s)')
    parser.add_argument('--model-config', type=str, default='./config/models/models.yaml',
                       help='Path to model config file')
    parser.add_argument('--encoder-config', type=str, default='./config/encoders/encoders.yaml',
                       help='Path to encoder config file')
    parser.add_argument('--encoder', type=str, default='t5_clap',
                       help='Encoder name (default: t5_clap)')
    parser.add_argument('--use-rope', action='store_true',
                       help='Use RoPE positional embeddings')
    parser.add_argument('--detailed', action='store_true',
                       help='Show detailed parameter breakdown by layer')
    
    args = parser.parse_args()
    
    # Load model config
    print(f"Loading model config from: {args.model_config}")
    with open(args.model_config, 'r') as f:
        model_configs = yaml.safe_load(f)
    
    if args.model not in model_configs:
        print(f"Error: Model '{args.model}' not found in config")
        print(f"Available models: {list(model_configs.keys())}")
        return
    
    model_cfg = model_configs[args.model]
    
    # Load encoder config
    print(f"Loading encoder config from: {args.encoder_config}")
    with open(args.encoder_config, 'r') as f:
        encoder_configs = yaml.safe_load(f)
    
    if args.encoder not in encoder_configs['cond_encoder_sets']:
        print(f"Error: Encoder '{args.encoder}' not found in config")
        print(f"Available encoders: {list(encoder_configs['cond_encoder_sets'].keys())}")
        return
    
    encoder_cfg = encoder_configs['cond_encoder_sets'][args.encoder]
    
    # Create model
    print(f"\nCreating model: {args.model}")
    model = get_flux_audio(
        args.model,
        config_path=None,
        latent_dim=model_cfg['latent_dim'],
        hidden_dim=model_cfg['hidden_dim'],
        depth=model_cfg['depth'],
        fused_depth=model_cfg['fused_depth'],
        num_heads=model_cfg['num_heads'],
        mlp_ratio=model_cfg['mlp_ratio'],
        latent_seq_len=model_cfg['latent_seq_len'],
        seq_cond_dim=encoder_cfg['seq_cond_dim'],
        seq_cond_seq_len=encoder_cfg['seq_cond_seq_len'],
        glob_cond_dim=encoder_cfg['glob_cond_dim'],
        use_rope=args.use_rope
    )
    
    # Count parameters
    param_counts = count_parameters(model)
    
    # Print results
    print("\n" + "="*70)
    print(f"MODEL: {args.model.upper()}")
    print("="*70)
    
    print("\nPARAMETER COUNTS:")
    print(f"  Total parameters:        {format_number(param_counts['total'])}")
    print(f"  Trainable parameters:    {format_number(param_counts['trainable'])}")
    print(f"  Non-trainable parameters: {format_number(param_counts['non_trainable'])}")
    
    print("\nMODEL ARCHITECTURE:")
    print(f"  Hidden dim:        {model_cfg['hidden_dim']}")
    print(f"  Depth:             {model_cfg['depth']} blocks")
    print(f"  Fused depth:       {model_cfg['fused_depth']} blocks")
    print(f"  Num heads:         {model_cfg['num_heads']}")
    print(f"  MLP ratio:         {model_cfg['mlp_ratio']}")
    print(f"  Latent dim:        {model_cfg['latent_dim']}")
    print(f"  Latent seq len:    {model_cfg['latent_seq_len']}")
    print(f"  Use RoPE:          {args.use_rope}")
    
    print("\nCONDITIONING:")
    print(f"  Encoder:           {args.encoder}")
    print(f"  Seq cond dim:      {encoder_cfg['seq_cond_dim']}")
    print(f"  Seq cond seq len:  {encoder_cfg['seq_cond_seq_len']}")
    print(f"  Glob cond dim:     {encoder_cfg['glob_cond_dim']}")
    
    print("\nMODEL SIZE (estimated):")
    # Calculate model size in different precisions
    size_fp32 = param_counts['total'] * 4 / (1024**2)  # 4 bytes per param
    size_fp16 = param_counts['total'] * 2 / (1024**2)  # 2 bytes per param
    print(f"  float32:  {size_fp32:.2f} MB")
    print(f"  bfloat16: {size_fp16:.2f} MB")
    
    # Detailed breakdown
    if args.detailed:
        print("\n" + "="*70)
        print("DETAILED PARAMETER BREAKDOWN BY MODULE:")
        print("="*70)
        
        layer_params = count_parameters_by_layer(model)
        
        # Sort by parameter count (descending)
        sorted_layers = sorted(layer_params.items(), key=lambda x: x[1], reverse=True)
        
        for name, count in sorted_layers:
            print(f"  {name:30s}: {format_number(count)}")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
