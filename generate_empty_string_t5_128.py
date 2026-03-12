#!/usr/bin/env python3
"""
Generate empty string T5 embedding with sequence length 128.
This is needed for the t5_clap encoder configuration.
"""

import torch
from transformers import T5EncoderModel, AutoTokenizer

def generate_empty_string_t5(seq_len=128, model_name="google/flan-t5-large"):
    """Generate empty string embedding for T5 encoder."""
    print(f"Loading T5 model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = T5EncoderModel.from_pretrained(model_name)
    model.eval()
    
    print(f"Generating empty string embedding with seq_len={seq_len}")
    
    # Tokenize empty string
    with torch.no_grad():
        inputs = tokenizer(
            [""],
            return_tensors="pt",
            padding="max_length",
            max_length=seq_len,
            truncation=True
        )
        
        # Get embeddings
        outputs = model(**inputs)
        empty_embedding = outputs.last_hidden_state[0]  # [seq_len, hidden_dim]
    
    print(f"Empty string embedding shape: {empty_embedding.shape}")
    
    return empty_embedding

if __name__ == "__main__":
    # Generate for seq_len=128 (t5_clap)
    empty_t5_128 = generate_empty_string_t5(seq_len=128)
    output_path = "weights/empty_string_t5_128.pth"
    torch.save(empty_t5_128, output_path)
    print(f"Saved to {output_path}")
    
    # Also generate for seq_len=77 (t5_clap_small) if it doesn't exist
    import os
    if not os.path.exists("weights/empty_string_t5_77.pth"):
        empty_t5_77 = generate_empty_string_t5(seq_len=77)
        output_path_77 = "weights/empty_string_t5_77.pth"
        torch.save(empty_t5_77, output_path_77)
        print(f"Saved to {output_path_77}")
    
    print("\nDone! Update encoder config to use:")
    print("  t5_clap: ./weights/empty_string_t5_128.pth")
    print("  t5_clap_small: ./weights/empty_string_t5_77.pth")
