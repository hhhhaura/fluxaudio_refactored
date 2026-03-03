#!/usr/bin/env python3
"""
Validate token lengths for test prompts using actual T5 tokenizer.
This script checks how many prompts exceed the 77-token limit.
"""

import pandas as pd
import numpy as np
from transformers import AutoTokenizer
from tqdm import tqdm

def main():
    # Load T5 tokenizer (same as used in training)
    print("Loading T5 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-large")
    
    # Load test TSV
    print("Loading test data...")
    df = pd.read_csv('data/jamendo_v1/test-memmap.tsv', sep='\t')
    
    print(f"Total test samples: {len(df)}\n")
    
    # Tokenize all captions and measure lengths
    token_lengths = []
    char_lengths = []
    truncated_samples = []
    
    print("Tokenizing captions...")
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        caption = row['caption']
        char_len = len(caption)
        
        # Tokenize WITHOUT truncation to see actual length
        tokens_full = tokenizer(caption, return_tensors="pt", add_special_tokens=True)
        actual_token_len = tokens_full.input_ids.shape[1]
        
        # Tokenize WITH truncation (as done in training/inference)
        tokens_truncated = tokenizer(
            caption,
            max_length=77,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        token_lengths.append(actual_token_len)
        char_lengths.append(char_len)
        
        # Track samples that get truncated
        if actual_token_len > 77:
            truncated_samples.append({
                'id': row['id'],
                'char_len': char_len,
                'token_len': actual_token_len,
                'tokens_lost': actual_token_len - 77,
                'caption': caption
            })
    
    token_lengths = np.array(token_lengths)
    char_lengths = np.array(char_lengths)
    
    # Statistics
    print("\n" + "="*70)
    print("TOKEN LENGTH DISTRIBUTION (Actual T5 Tokenization)")
    print("="*70)
    print(f"Total samples: {len(df)}")
    print(f"\nToken Statistics:")
    print(f"  Mean: {token_lengths.mean():.1f} tokens")
    print(f"  Median: {np.median(token_lengths):.1f} tokens")
    print(f"  Min: {token_lengths.min()} tokens")
    print(f"  Max: {token_lengths.max()} tokens")
    print(f"  Std Dev: {token_lengths.std():.1f} tokens")
    
    print(f"\nPercentiles:")
    print(f"  25th: {np.percentile(token_lengths, 25):.1f} tokens")
    print(f"  50th: {np.percentile(token_lengths, 50):.1f} tokens")
    print(f"  75th: {np.percentile(token_lengths, 75):.1f} tokens")
    print(f"  90th: {np.percentile(token_lengths, 90):.1f} tokens")
    print(f"  95th: {np.percentile(token_lengths, 95):.1f} tokens")
    print(f"  99th: {np.percentile(token_lengths, 99):.1f} tokens")
    
    print(f"\nToken Length Distribution:")
    print(f"  < 50 tokens: {(token_lengths < 50).sum()} ({(token_lengths < 50).sum()/len(df)*100:.1f}%)")
    print(f"  50-77 tokens: {((token_lengths >= 50) & (token_lengths <= 77)).sum()} ({((token_lengths >= 50) & (token_lengths <= 77)).sum()/len(df)*100:.1f}%)")
    print(f"  78-100 tokens: {((token_lengths > 77) & (token_lengths <= 100)).sum()} ({((token_lengths > 77) & (token_lengths <= 100)).sum()/len(df)*100:.1f}%)")
    print(f"  101-150 tokens: {((token_lengths > 100) & (token_lengths <= 150)).sum()} ({((token_lengths > 100) & (token_lengths <= 150)).sum()/len(df)*100:.1f}%)")
    print(f"  > 150 tokens: {(token_lengths > 150).sum()} ({(token_lengths > 150).sum()/len(df)*100:.1f}%)")
    
    # Critical findings
    num_truncated = (token_lengths > 77).sum()
    print(f"\n" + "="*70)
    print(f"⚠️  TRUNCATION ANALYSIS")
    print("="*70)
    print(f"Samples exceeding 77-token limit: {num_truncated} ({num_truncated/len(df)*100:.1f}%)")
    print(f"Samples within limit (≤77 tokens): {(token_lengths <= 77).sum()} ({(token_lengths <= 77).sum()/len(df)*100:.1f}%)")
    
    if num_truncated > 0:
        tokens_lost = token_lengths[token_lengths > 77] - 77
        print(f"\nFor truncated samples:")
        print(f"  Mean tokens lost: {tokens_lost.mean():.1f}")
        print(f"  Median tokens lost: {np.median(tokens_lost):.1f}")
        print(f"  Max tokens lost: {tokens_lost.max()}")
    
    # Character to token ratio
    print(f"\n" + "="*70)
    print(f"CHARACTER-TO-TOKEN RATIO ANALYSIS")
    print("="*70)
    char_per_token = char_lengths / token_lengths
    print(f"Average characters per token: {char_per_token.mean():.2f}")
    print(f"Median characters per token: {np.median(char_per_token):.2f}")
    print(f"77 tokens ≈ {77 * char_per_token.mean():.0f} characters (based on actual data)")
    
    # Show examples of truncated samples
    if truncated_samples:
        print(f"\n" + "="*70)
        print(f"EXAMPLES OF TRUNCATED SAMPLES (showing first 5)")
        print("="*70)
        for i, sample in enumerate(truncated_samples[:5]):
            print(f"\n[{i+1}] ID: {sample['id']}")
            print(f"    Characters: {sample['char_len']}")
            print(f"    Actual tokens: {sample['token_len']}")
            print(f"    Tokens lost: {sample['tokens_lost']}")
            print(f"    Caption: {sample['caption'][:150]}...")
    
    # Save detailed results
    output_file = 'token_length_analysis.txt'
    with open(output_file, 'w') as f:
        f.write("="*70 + "\n")
        f.write("DETAILED TOKEN LENGTH ANALYSIS\n")
        f.write("="*70 + "\n\n")
        f.write(f"Total samples: {len(df)}\n")
        f.write(f"Samples truncated: {num_truncated} ({num_truncated/len(df)*100:.1f}%)\n")
        f.write(f"Mean token length: {token_lengths.mean():.1f}\n")
        f.write(f"Median token length: {np.median(token_lengths):.1f}\n")
        f.write(f"Max token length: {token_lengths.max()}\n\n")
        
        f.write("All truncated samples:\n")
        f.write("-"*70 + "\n")
        for sample in truncated_samples:
            f.write(f"\nID: {sample['id']}\n")
            f.write(f"Chars: {sample['char_len']}, Tokens: {sample['token_len']}, Lost: {sample['tokens_lost']}\n")
            f.write(f"Caption: {sample['caption']}\n")
    
    print(f"\n\nDetailed results saved to: {output_file}")
    print("="*70)

if __name__ == "__main__":
    main()
