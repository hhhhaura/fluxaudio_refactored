#!/usr/bin/env python3
"""
Phase 0: Batch optimize captions BEFORE TSV preparation.
Allows selection of which caption type to optimize (MF, Qwen, or both).
"""

import argparse
import logging
from pathlib import Path
import json
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import re

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger()


class PromptOptimizer:
    """Optimizes captions using Qwen3.5-0.8B for better T5/CLAP alignment."""
    
    def __init__(self, model_name="Qwen/Qwen3.5-0.8B", device="cuda"):
        log.info(f"Loading prompt optimizer model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            torch_dtype=torch.bfloat16
        ).to(device)
        self.device = device
        
    def order_caption(self, raw_text: str) -> str:
        """Optimize single caption for T5/CLAP alignment."""
        system_instruction = (
            "You are a music prompt engineer. Your goal is a hybrid optimization:\n"
            "1. T5 ENFORCEMENT: Move [Genre] and [Main Instruments] to the first 5 words.\n"
            "2. CLAP PRESERVATION: Do not delete ANY terms or details. Keep 'pounding', 'warm', 'distorted', etc, or even the specified progression.\n"
            "3. FORMAT: Start with a clear category sentence, then a highly descriptive technical paragraph."
        )
        
        few_shot = """### EXAMPLE
Input: "fast dark techno with heavy kicks and industrial reverb"
Output: "Industrial Dark Techno. This fast-paced track features heavy kick drums and is characterized by aggressive industrial reverb and dark, distorted textures."

### TASK
Input: "{raw_input}"
Output:"""
        
        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": f"/no_think {few_shot.format(raw_input=raw_text)}"}
        ]
        
        text = self.tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True, 
            enable_thinking=False 
        )
        
        inputs = self.tokenizer([text], return_tensors="pt").to(self.device)
        outputs = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True).split("assistant\n")[-1].strip()
        
        # Final cleanup to remove any residual <think> artifacts
        clean_response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL).strip()
        return clean_response


def optimize_caption_file(
    input_json: str,
    output_tsv: str,
    optimizer: PromptOptimizer,
    batch_size: int = 1
):
    """Optimize captions and write to TSV format incrementally."""
    
    # Load input
    log.info(f"Loading captions from {input_json}")
    with open(input_json, 'r') as f:
        data = json.load(f)
    
    log.info(f"Total entries: {len(data)}")
    
    # Get unique captions to avoid redundant optimization
    unique_captions = {}
    caption_to_paths = {}  # Map caption to list of paths that use it
    
    for item in data:
        caption = item['caption']
        path = item['path']
        
        if caption not in unique_captions:
            unique_captions[caption] = None
            caption_to_paths[caption] = []
        caption_to_paths[caption].append(path)
    
    log.info(f"Unique captions: {len(unique_captions)}")
    
    # Open output TSV file and write header
    log.info(f"Writing optimized captions incrementally to {output_tsv}")
    with open(output_tsv, 'w') as f:
        f.write('path\tcaption\n')
    
    # Optimize unique captions and write entries immediately
    caption_list = list(unique_captions.keys())
    optimized_count = 0
    total_written = 0
    
    for i in tqdm(range(0, len(caption_list), batch_size), desc="Optimizing and writing"):
        batch = caption_list[i:i + batch_size]
        
        for caption in batch:
            # Optimize caption
            try:
                opt_caption = optimizer.order_caption(caption)
                optimized_count += 1
            except Exception as e:
                log.error(f"Error optimizing caption: {e}")
                opt_caption = caption  # Fallback to original
            
            # Escape tabs and newlines
            safe_caption = opt_caption.replace('\t', ' ').replace('\n', ' ')
            
            # Write all entries that use this caption immediately
            with open(output_tsv, 'a') as f:
                for path in caption_to_paths[caption]:
                    f.write(f"{path}\t{safe_caption}\n")
                    total_written += 1
    
    log.info(f"Saved {total_written} entries ({optimized_count} unique captions optimized)")


def main():
    parser = argparse.ArgumentParser(description='Phase 0: Batch optimize captions')
    parser.add_argument('--mf_json', type=str, 
                       default='/home/hhhhaura/dmir_lab/datasets/jamendo/captions/jamendo_mf.json',
                       help='Path to MF captions JSON')
    parser.add_argument('--qwen_json', type=str,
                       default='/home/hhhhaura/dmir_lab/datasets/jamendo/captions/jamendo_qwen.json',
                       help='Path to Qwen captions JSON')
    parser.add_argument('--output_dir', type=str,
                       default='/home/hhhhaura/dmir_lab/datasets/jamendo/captions',
                       help='Output directory for optimized captions')
    parser.add_argument('--caption_type', type=str, choices=['mf', 'qwen', 'both'], default='both',
                       help='Which caption type to optimize: mf, qwen, or both')
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size for optimization (1 is safest)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize optimizer
    log.info("="*60)
    log.info("Phase 0: Caption Optimization")
    log.info(f"Caption type: {args.caption_type}")
    log.info("="*60)
    
    optimizer = PromptOptimizer(device=args.device)
    
    # Optimize MF captions
    if args.caption_type in ['mf', 'both']:
        log.info("\n" + "="*60)
        log.info("Optimizing MF captions...")
        log.info("="*60)
        
        mf_output = output_dir / 'jamendo_mf_optimized.tsv'
        optimize_caption_file(
            input_json=args.mf_json,
            output_tsv=str(mf_output),
            optimizer=optimizer,
            batch_size=args.batch_size
        )
    
    # Optimize Qwen captions
    if args.caption_type in ['qwen', 'both']:
        log.info("\n" + "="*60)
        log.info("Optimizing Qwen captions...")
        log.info("="*60)
        
        qwen_output = output_dir / 'jamendo_qwen_optimized.tsv'
        optimize_caption_file(
            input_json=args.qwen_json,
            output_tsv=str(qwen_output),
            optimizer=optimizer,
            batch_size=args.batch_size
        )
    
    log.info("\n" + "="*60)
    log.info("Phase 0 completed!")
    log.info("="*60)
    log.info(f"\nOptimized caption files saved to: {output_dir}")
    if args.caption_type in ['mf', 'both']:
        log.info(f"  MF: jamendo_mf_optimized.tsv")
    if args.caption_type in ['qwen', 'both']:
        log.info(f"  Qwen: jamendo_qwen_optimized.tsv")
    log.info(f"\nNext: Run TSV preparation with --use_optimized_captions")


if __name__ == '__main__':
    main()
