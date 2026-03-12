# Jamendo v2 Dataset Preparation

This directory contains scripts for preparing the Jamendo v2 dataset with CLAP-based filtering and prompt optimization.

## Overview

The v2 pipeline implements a quality-aware data preparation strategy:

### Training Data
1. **Extract 20 random 10-second segments** from each audio file
2. **Compute CLAP scores** between each segment and the original caption
3. **Select top 3 segments** based on CLAP thresholds:
   - Priority: segments with CLAP > 0.33 (bucket=1)
   - Fallback: segments with CLAP > 0.2 (bucket=0)
   - Discard: audio files with < 3 segments above 0.2
4. **Optimize captions** using Qwen3.5-0.8B for better T5/CLAP alignment
5. **Create entries** for both MF and Qwen captions
   - Result: Up to 3 segments × 2 caption types = 6 samples per audio

### Val/Test Data
1. **Extract 1 random segment** per audio file (10 seconds)
2. **Randomly select** either MF or Qwen caption
3. **Optimize caption** using Qwen3.5-0.8B
4. **No bucket column** (quality filtering only for training)

## TSV Format

### Training TSV (`train-memmap.tsv`)
```tsv
id                      caption                                 opt_prompt                              bucket
12345_mf_0             Original MF caption text...             Optimized MF caption text...            1
12345_mf_1             Original MF caption text...             Optimized MF caption text...            0
12345_qwen_0           Original Qwen caption text...           Optimized Qwen caption text...          1
```

Columns:
- `id`: Unique sample ID (format: `{base_id}_{caption_type}_{segment_idx}`)
- `caption`: Original caption (MF or Qwen)
- `opt_prompt`: Optimized caption for better T5/CLAP alignment
- `bucket`: Quality indicator (1 if CLAP>0.33, 0 if 0.2<CLAP<0.33)

### Val/Test TSV (`val-memmap.tsv`, `test-memmap.tsv`)
```tsv
id                      caption                                 opt_prompt
12345_mf_0             Original caption text...                Optimized caption text...
```

Columns:
- `id`: Unique sample ID
- `caption`: Original caption
- `opt_prompt`: Optimized caption
- **No bucket column**

## Scripts

### 1. `prepare_jamendo_tsv_v2.py`
Prepares TSV files with CLAP-based filtering and prompt optimization.

**Key Features:**
- Extracts 20 segments per audio for CLAP scoring
- Computes CLAP(segment, original_caption) for each segment
- Selects top 3 segments based on thresholds
- Optimizes captions using Qwen3.5-0.8B
- Assigns per-segment bucket values

**Usage:**
```bash
python prepare_jamendo_tsv_v2.py \
    --mf_json /path/to/jamendo_mf.json \
    --qwen_json /path/to/jamendo_qwen.json \
    --audio_root /path/to/separated_full \
    --output_dir /path/to/output \
    --clap_checkpoint /path/to/clap_checkpoint.pt \
    --num_segments 20 \
    --top_k_segments 3 \
    --clap_threshold_high 0.33 \
    --clap_threshold_low 0.2
```

**Arguments:**
- `--num_segments`: Number of segments to extract for CLAP scoring (default: 20)
- `--top_k_segments`: Number of top segments to keep (default: 3)
- `--clap_threshold_high`: High threshold for bucket=1 (default: 0.33)
- `--clap_threshold_low`: Low threshold for filtering (default: 0.2)
- `--segment_duration`: Duration of each segment in seconds (default: 10.0)

### 2. `extract_jamendo_features_v2.py`
Extracts audio latents and text embeddings from the prepared TSV files.

**Key Features:**
- Extracts VAE latents for the specific audio segment
- Generates T5+CLAP embeddings from `opt_prompt` (or `caption`)
- Saves NPZ files with mean, std, seq_cond, glob_cond

**Usage:**
```bash
python extract_jamendo_features_v2.py \
    --data_dir /path/to/jamendo_v2 \
    --audio_root /path/to/separated_full \
    --vae_ckpt weights/v1-16.pth \
    --encoder_config config/encoders/encoders.yaml \
    --splits train val test \
    --use_opt_prompt
```

**Arguments:**
- `--use_opt_prompt`: Use optimized prompts for embeddings (default: True)
- `--use_caption`: Use original captions instead of optimized prompts
- `--duration`: Target duration in seconds (default: 10.0)

### 3. `run_pipeline.sh`
Runs the complete pipeline from TSV creation to feature extraction.

**Usage:**
```bash
./run_pipeline.sh
```

This script:
1. Prepares TSV files with CLAP filtering
2. Extracts features (audio latents + text embeddings)
3. Computes latent statistics

## Pipeline Workflow

```
┌─────────────────────────────────────────────────────────────┐
│ Step 1: prepare_jamendo_tsv_v2.py                          │
├─────────────────────────────────────────────────────────────┤
│ Input:  jamendo_mf.json, jamendo_qwen.json, audio files    │
│ Output: train/val/test-memmap.tsv, train/val/test-full.tsv │
│                                                             │
│ For each audio:                                             │
│   1. Extract 20 random 10s segments                         │
│   2. Compute CLAP(segment, caption)                         │
│   3. Select top 3 segments (CLAP > 0.33 or > 0.2)          │
│   4. Optimize captions with Qwen3.5                         │
│   5. Create entries for MF + Qwen captions                  │
│   6. Assign bucket per segment                              │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ Step 2: extract_jamendo_features_v2.py                     │
├─────────────────────────────────────────────────────────────┤
│ Input:  TSV files, audio files                             │
│ Output: NPZ files (mean, std, seq_cond, glob_cond)         │
│                                                             │
│ For each sample:                                            │
│   1. Load specific audio segment                            │
│   2. Extract VAE latents (mean, std)                        │
│   3. Generate T5 embeddings from opt_prompt                 │
│   4. Generate CLAP embeddings from opt_prompt               │
│   5. Save NPZ file                                          │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ Step 3: compute_latent_stats                               │
├─────────────────────────────────────────────────────────────┤
│ Input:  train-npz-t5-clap/                                  │
│ Output: latent_mean.pt, latent_std.pt                      │
└─────────────────────────────────────────────────────────────┘
```

## Key Differences from v1

| Feature | v1 | v2 |
|---------|----|----|
| Segment selection | Random 5 clips | CLAP-filtered top 3 from 20 |
| Caption optimization | None | Qwen3.5-0.8B optimization |
| Quality indicator | None | Bucket column (per segment) |
| Text embeddings | Original caption | Optimized prompt |
| Training samples/audio | 10 (5×2 captions) | Up to 6 (3×2 captions) |
| Quality filtering | None | CLAP > 0.2 threshold |

## Expected Output

After running the pipeline, you should have:

```
jamendo_v2/
├── train-memmap.tsv          # Training TSV (id, caption, opt_prompt, bucket)
├── val-memmap.tsv            # Validation TSV (id, caption, opt_prompt)
├── test-memmap.tsv           # Test TSV (id, caption, opt_prompt)
├── train-full.tsv            # Full training metadata
├── val-full.tsv              # Full validation metadata
├── test-full.tsv             # Full test metadata
├── train-npz-t5-clap/        # Training NPZ files
├── val-npz-t5-clap/          # Validation NPZ files
├── test-npz-t5-clap/         # Test NPZ files
├── latent_mean.pt            # Latent statistics (mean)
└── latent_std.pt             # Latent statistics (std)
```

## Dataset Statistics (Expected)

Based on ~50k audio files:

- **Training:**
  - Audio files: ~40k
  - Samples: ~120k-240k (3-6 per audio, depending on CLAP filtering)
  - Bucket 1 (CLAP>0.33): ~60-80%
  - Bucket 0 (0.2<CLAP<0.33): ~20-40%

- **Validation:** 1000 samples
- **Test:** 1000 samples

## Requirements

### Python Packages
```bash
pip install torch torchaudio librosa soundfile
pip install transformers laion-clap
pip install pandas numpy scikit-learn tqdm
```

### Model Checkpoints
- CLAP: `music_speech_audioset_epoch_15_esc_89.98.pt`
- VAE: `v1-16.pth`
- Qwen3.5-0.8B: Downloaded automatically via Hugging Face

### GPU Requirements
- CLAP scoring: ~4GB VRAM
- Prompt optimization: ~2GB VRAM
- Feature extraction: ~8GB VRAM
- **Recommended:** 16GB+ VRAM for comfortable processing

## Troubleshooting

### Out of Memory during CLAP scoring
- Reduce batch size in CLAP computation
- Process fewer audio files at once
- Use CPU for CLAP scoring (slower but uses less VRAM)

### Prompt optimization is slow
- This is expected - Qwen3.5 inference takes ~1-2s per caption
- Consider processing in batches or using multiple GPUs
- For testing, you can skip optimization with `--use_caption` flag

### Audio segments not found
- Check that `segment_idx` in TSV matches the extracted segments
- Verify audio paths in full TSV files
- Ensure random seed consistency between TSV creation and feature extraction

## Next Steps

After preparing the dataset:

1. **Create dataset config YAML:**
   ```yaml
   # config/datasets/jamendo_v2_t5clap.yaml
   name: jamendo_v2_t5clap
   tsv_template: /path/to/jamendo_v2/{split}-memmap.tsv
   npz_dir_template: /path/to/jamendo_v2/{split}-npz-t5-clap
   latent_mean_path: /path/to/jamendo_v2/latent_mean.pt
   latent_std_path: /path/to/jamendo_v2/latent_std.pt
   splits:
     train:
       tag: train
     val:
       tag: val
     test:
       tag: test
   ```

2. **Update training config** to use `jamendo_v2`

3. **Start training** with bucket-aware sampling (optional)

## Notes

- **Segment reproducibility:** The same `random_seed` and `base_id` ensure the same segments are extracted during TSV creation and feature extraction
- **Bucket usage:** The bucket column can be used for curriculum learning or quality-weighted sampling during training
- **Caption choice:** Both original and optimized captions are saved, allowing flexibility in which to use for training
- **CLAP threshold tuning:** Adjust `clap_threshold_high` and `clap_threshold_low` based on your dataset's CLAP score distribution
