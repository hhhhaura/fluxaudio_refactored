#!/usr/bin/env python3
"""
Threaded CLAP score computation for Jamendo validation dataset.
Uses multiple threads with separate CLAP models on different GPUs.
This version is more efficient than multiprocessing for GPU workloads.
"""

import os
import pandas as pd
import numpy as np
import torch
import librosa
import random
from tqdm import tqdm
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import laion_clap

# Configuration
TSV_PATH = "/home/hhhhaura/dmir_lab/ICME26-ATTM/v1/data/jamendo_v1/test-full.tsv"
WAV_ROOT = "/home/hhhhaura/dmir_lab/datasets/jamendo/separated_full"
NUM_SEGMENTS = 1
SEGMENT_DURATION = 10
SAMPLE_RATE = 48000
NUM_WORKERS = 4  # Number of parallel CLAP models (adjust based on GPU memory)
OUTPUT_PLOT = "clap_score_distribution_test.png"


class CLAPWorker:
    """Worker class that maintains a CLAP model on a specific GPU"""
    
    def __init__(self, gpu_id):
        self.gpu_id = gpu_id
        self.device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.lock = threading.Lock()
        
    def initialize(self):
        """Initialize the CLAP model (called in worker thread)"""
        with self.lock:
            if self.model is None:
                print(f"Initializing CLAP model on {self.device}")
                self.model = laion_clap.CLAP_Module(enable_fusion=False, device=self.device)
                self.model.load_ckpt()
    
    def process_item(self, idx, row):
        """Process a single audio file"""
        if self.model is None:
            self.initialize()
        
        try:
            # Extract path and caption from row
            audio_path = row['path']
            caption = row['caption']
            
            # Construct full audio path
            full_audio_path = os.path.join(WAV_ROOT, audio_path)
            
            if not os.path.exists(full_audio_path):
                return None, f"File not found: {full_audio_path}"
            
            # Get audio segments
            segments = get_random_segments(full_audio_path)
            if segments is None:
                return None, f"Failed to load audio: {full_audio_path}"
            
            # Compute CLAP scores
            with self.lock:
                scores = compute_clap_score(segments, caption, self.model)
            
            if scores is not None:
                return scores.tolist(), None
            else:
                return None, "Failed to compute CLAP score"
                
        except Exception as e:
            return None, f"Error processing {idx}: {str(e)}"


def get_random_segments(audio_path, num_segments=NUM_SEGMENTS, segment_duration=SEGMENT_DURATION, sr=SAMPLE_RATE):
    """Extract random segments from audio file"""
    try:
        audio, _ = librosa.load(audio_path, sr=sr, mono=True)
        total_duration = len(audio) / sr
        segment_samples = segment_duration * sr
        
        segments = []
        if total_duration <= segment_duration:
            # Pad if audio is shorter than segment duration
            if len(audio) < segment_samples:
                audio = np.pad(audio, (0, segment_samples - len(audio)))
            segments = [audio[:segment_samples]] * num_segments
        else:
            max_start = len(audio) - segment_samples
            for _ in range(num_segments):
                start = random.randint(0, max_start)
                segments.append(audio[start:start + segment_samples])
        
        return np.stack(segments)
    except Exception as e:
        return None


def compute_clap_score(audio_segments, text, model):
    """Compute CLAP score between audio segments and text"""
    try:
        with torch.no_grad():
            # Convert numpy array to tensor if needed
            if isinstance(audio_segments, np.ndarray):
                audio_segments = torch.from_numpy(audio_segments).float()
            
            # Get embeddings
            audio_embed = model.get_audio_embedding_from_data(x=audio_segments, use_tensor=True)
            text_embed = model.get_text_embedding([text] * len(audio_segments), use_tensor=True)
            
            # Normalize embeddings
            audio_embed = audio_embed / audio_embed.norm(dim=1, keepdim=True)
            text_embed = text_embed / text_embed.norm(dim=1, keepdim=True)
            
            # Compute cosine similarity
            scores = (audio_embed * text_embed).sum(dim=1).cpu().numpy()
        
        return scores
    except Exception as e:
        print(f"Error computing CLAP score: {e}")
        import traceback
        traceback.print_exc()
        return None


def parallel_process_threaded(df, num_workers=NUM_WORKERS):
    """Process dataframe in parallel using multiple threads"""
    # Check available GPUs
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    num_workers = min(num_workers, num_gpus)
    
    print(f"Using {num_workers} workers on {num_gpus} GPU(s)")
    
    # Create workers (one per GPU)
    workers = [CLAPWorker(i % num_gpus) for i in range(num_workers)]
    
    all_scores = []
    errors = []
    
    # Process items in parallel using ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        # Submit all tasks
        future_to_idx = {}
        for idx, row in df.iterrows():
            worker = workers[len(future_to_idx) % num_workers]
            future = executor.submit(worker.process_item, idx, row)
            future_to_idx[future] = idx
        
        # Collect results with progress bar
        with tqdm(total=len(future_to_idx), desc="Processing audio files") as pbar:
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    scores, error = future.result()
                    if scores is not None:
                        all_scores.extend(scores)
                    elif error is not None:
                        errors.append(error)
                except Exception as e:
                    errors.append(f"Exception for index {idx}: {str(e)}")
                
                pbar.update(1)
    
    # Print error summary
    if errors:
        print(f"\n{len(errors)} errors occurred during processing")
        if len(errors) <= 10:
            for error in errors:
                print(f"  - {error}")
        else:
            print(f"  First 10 errors:")
            for error in errors[:10]:
                print(f"  - {error}")
    
    return all_scores


def main():
    print(f"Loading TSV from: {TSV_PATH}")
    print(f"Audio root: {WAV_ROOT}")
    
    # Read the TSV file
    df = pd.read_csv(TSV_PATH, sep='\t', index_col=0)
    print(f"Loaded {len(df)} entries from TSV")
    
    # Check if required columns exist
    if 'path' not in df.columns or 'caption' not in df.columns:
        print("Error: TSV must contain 'path' and 'caption' columns")
        print(f"Available columns: {df.columns.tolist()}")
        return
    
    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Process all entries in parallel
    print("\nProcessing audio files...")
    all_scores = parallel_process_threaded(df, num_workers=NUM_WORKERS)
    
    if len(all_scores) == 0:
        print("Error: No scores computed!")
        return
    
    # Convert to numpy array
    all_scores = np.array(all_scores)
    
    # Plot distribution
    plt.figure(figsize=(10, 6))
    plt.hist(all_scores, bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('CLAP Score')
    plt.ylabel('Frequency')
    plt.title('Distribution of CLAP Scores on Test Dataset')
    plt.axvline(np.mean(all_scores), color='r', linestyle='--', 
                label=f'Mean: {np.mean(all_scores):.4f}')
    plt.axvline(np.median(all_scores), color='g', linestyle='--', 
                label=f'Median: {np.median(all_scores):.4f}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT, dpi=300)
    print(f"\nPlot saved to: {OUTPUT_PLOT}")
    
    # Print statistics
    print("\n" + "="*50)
    print("CLAP Score Statistics")
    print("="*50)
    print(f"Total samples: {len(all_scores)}")
    print(f"Mean CLAP Score: {np.mean(all_scores):.4f}")
    print(f"Std CLAP Score: {np.std(all_scores):.4f}")
    print(f"Median CLAP Score: {np.median(all_scores):.4f}")
    print(f"Min CLAP Score: {np.min(all_scores):.4f}")
    print(f"Max CLAP Score: {np.max(all_scores):.4f}")
    print(f"25th percentile: {np.percentile(all_scores, 25):.4f}")
    print(f"75th percentile: {np.percentile(all_scores, 75):.4f}")
    print("="*50)
    
    # Save scores to file
    scores_output = "clap_scores.npy"
    np.save(scores_output, all_scores)
    print(f"\nScores saved to: {scores_output}")


if __name__ == "__main__":
    main()
