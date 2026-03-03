# Jamendo V1 Dataset Preprocessing

This directory contains scripts to preprocess the Jamendo dataset for FluxAudio training.

## Dataset Overview

- **Source**: Jamendo instrumental tracks from separated_full directory
- **Captions**: Two types per track (MF and Qwen captions)
- **Training samples**: ~44,561 audio files × 2 captions × 5 clips = ~445,610 samples (10s clips)
- **Val/Test samples**: 1000 samples each (10s clips, randomly selected caption)
- **Splits**: 80% train, 10% val (limited to 1000), 10% test (limited to 1000)

## Files

- `prepare_jamendo_tsv.py`: Creates train/val/test TSV files with both caption types
- `extract_jamendo_features.py`: Extracts VAE latents and T5+CLAP text embeddings
- `run_preprocessing.sh`: Full preprocessing pipeline script
- `README.md`: This file

## Quick Start

### Option 1: Run Full Pipeline (Recommended)

```bash
cd /home/hhhhaura/dmir_lab/ICME26-ATTM/v1
bash data/scripts/jamendo_v1/run_preprocessing.sh
```

This will:
1. Create TSV files with train/val/test splits
2. Extract audio latents and text embeddings for all samples
3. Compute latent statistics from training data

### Option 2: Run Steps Manually

Activate conda environment first:
```bash
conda activate icme26
cd /home/hhhhaura/dmir_lab/ICME26-ATTM/v1
```

#### Step 1: Prepare TSV Files

```bash
python data/scripts/jamendo_v1/prepare_jamendo_tsv.py \
    --mf_json /home/hhhhaura/dmir_lab/datasets/jamendo/captions/jamendo_mf.json \
    --qwen_json /home/hhhhaura/dmir_lab/datasets/jamendo/captions/jamendo_qwen.json \
    --audio_root /home/hhhhaura/dmir_lab/datasets/jamendo/separated_full \
    --output_dir data/jamendo_v1 \
    --train_clips 5 \
    --val_test_clips 1 \
    --max_val_samples 1000 \
    --max_test_samples 1000
```

This creates:
- `data/jamendo_v1/train-memmap.tsv` (id, caption)
- `data/jamendo_v1/val-memmap.tsv` (id, caption)
- `data/jamendo_v1/test-memmap.tsv` (id, caption)
- `data/jamendo_v1/*-full.tsv` (full metadata for reference)

#### Step 2: Extract Features

```bash
python data/scripts/jamendo_v1/extract_jamendo_features.py \
    --data_dir data/jamendo_v1 \
    --audio_root /home/hhhhaura/dmir_lab/datasets/jamendo/separated_full \
    --vae_ckpt weights/v1-16.pth \
    --vocoder_ckpt weights/best_netG.pt \
    --encoder_config config/encoders/encoders.yaml \
    --splits train val test \
    --device cuda \
    --train_clips 5 \
    --val_test_clips 1 \
    --train_duration 10.0
```

This creates NPZ files in:
- `data/jamendo_v1/train-npz-t5-clap/`
- `data/jamendo_v1/val-npz-t5-clap/`
- `data/jamendo_v1/test-npz-t5-clap/`

Each NPZ contains: `mean`, `std`, `seq_cond`, `glob_cond`

#### Step 3: Compute Latent Statistics

```bash
python -m fluxaudio.data.extraction.compute_latent_stats \
    --npz_dir data/jamendo_v1/train-npz-t5-clap \
    --output_dir data/jamendo_v1
```

This creates:
- `data/jamendo_v1/latent_mean.pt`
- `data/jamendo_v1/latent_std.pt`

## Training

After preprocessing, start training with:

```bash
conda activate icme26
cd /home/hhhhaura/dmir_lab/ICME26-ATTM/v1
python train.py --config-path config --config-name train_fluxaudio_s_t5clap_jamendo_v1
```

## Configuration Files

- **Dataset config**: `config/datasets/jamendo_v1_t5clap.yaml`
- **Training config**: `config/train_fluxaudio_s_t5clap_jamendo_v1.yaml`

## Data Format

### TSV Files
- **ID format**: `{base_id}_{caption_type}_{clip_idx}`
  - Training examples: `1234_mf_0`, `1234_mf_1`, ..., `1234_mf_4`, `1234_qwen_0`, ..., `1234_qwen_4`
  - Val/Test examples: `5678_mf_0` or `5678_qwen_0` (randomly selected)
- **Columns**: `id`, `caption`

### NPZ Files
Each NPZ file contains:
- `mean`: VAE latent mean, shape `[latent_seq_len, 20]`
- `std`: VAE latent std, shape `[latent_seq_len, 20]`
- `seq_cond`: T5 text embeddings, shape `[77, 1024]`
- `glob_cond`: CLAP text embeddings, shape `[512]`

## Notes

- **Training**: Uses both MF and Qwen captions with 5 random 10-second clips each = 10 samples per audio file
- **Val/Test**: Randomly selects either MF or Qwen caption, uses 1 random 10-second clip, limited to max 1000 samples each
- The scripts skip already-processed NPZ files to allow resuming interrupted runs
- CUDA cache is cleared periodically to avoid memory issues with large files
- All paths are absolute to avoid confusion in multi-directory workflows
- Random seed ensures reproducible clip sampling and caption selection
