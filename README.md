# FluxAudio: Flow Matching Text-to-Audio Generation

FluxAudio is a flow matching based text-to-audio generator that uses a Flux-style Diffusion Transformer (DiT) architecture with pretrained text encoders for high-quality audio synthesis.

## Table of Contents

- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Configuration System](#configuration-system)
- [Data Preparation](#data-preparation)
- [Training](#training)
- [Inference](#inference)
- [Evaluation](#evaluation)
- [Model Architecture](#model-architecture)
- [Pretrained Weights](#pretrained-weights)

---

## Project Structure

```
FluxAudio/
├── config/                          # All configuration files (YAML-based)
│   ├── models/
│   │   └── models.yaml             # Model architecture definitions
│   ├── encoders/
│   │   └── encoders.yaml           # Text encoder configurations
│   ├── datasets/                     # Dataset 
│   │       ├── audiocaps_t5clap.yaml
│   │       ├── song_describer_t5clap.yaml
│   │       └── ...
│   ├── train_*.yaml                # Training configurations
│   ├── infer_*.yaml                # Inference configurations
│   └── eval_*.yaml                 # Evaluation configurations
│
├── fluxaudio/                      # Main package
│   ├── model/                      # Model implementations
│   │   ├── networks.py            # FluxAudio DiT architecture
│   │   └── utils/
│   │       └── features_utils.py  # Text/audio encoders
│   ├── data/                       # Data loading and processing
│   │   ├── extracted_audio.py     # Dataset class for pre-extracted features
│   │   └── extraction/            # Feature extraction scripts
│   ├── runner_flowmatching.py     # Training/validation runner
│   └── eval_utils.py              # Evaluation utilities
│
├── scripts/                        # Shell scripts for running experiments
│   ├── train_fluxaudio.sh
│   ├── infer_fluxaudio.sh
│   └── eval_fluxaudio.sh
│
├── data/                           # Data directory (not in repo)
│   ├── audiocaps/
│   ├── song_describer/
│   └── ...
│
├── weights/                        # Model checkpoints (not in repo)
│   ├── v1-16.pth                  # VAE encoder (16kHz)
│   ├── best_netG.pt               # BigVGAN vocoder
│   ├── empty_string_t5.pth        # Empty string features for CFG
│   └── ...
│
├── train.py                        # Training entry point
├── infer.py                        # Inference entry point
├── eval.py                         # Evaluation entry point
└── pyproject.toml                  # Package dependencies
```

---

## Installation

### Requirements

- Python >= 3.9
- CUDA-capable GPU (recommended)
- 16GB+ GPU memory for training

### Setup

1. **Clone the repository:**
```bash
git clone <repository-url>
cd FluxAudio
```

2. **Create conda environment:**
```bash
conda create -n fluxaudio python=3.11
conda activate fluxaudio
```

3. **Install the package:**
```bash
pip install -e .
```

This will install all dependencies including:
- PyTorch >= 2.5.1
- Transformers (for sequence conditioning encoders like T5)
- LAION-CLAP (for global conditioning encoders like CLAP)
- Hydra (for configuration management)
- And more (see `pyproject.toml`)

4. **Download pretrained weights:**

You need the following checkpoints in `weights/`:
- `v1-16.pth` - VAE encoder for 16kHz audio
- `best_netG.pt` - BigVGAN vocoder
- `music_speech_audioset_epoch_15_esc_89.98.pt` - Example glob_cond encoder (CLAP checkpoint)

Seq_cond encoders (e.g., T5) will be downloaded automatically from HuggingFace.

---

## Quick Start

### Inference (Generate Audio from Text)

```bash
# Edit config/infer_fluxaudio_s_t5clap.yaml to set your checkpoint path and prompt
bash scripts/infer_fluxaudio.sh
```

Or directly:
```bash
python infer.py \
    --config-path config \
    --config-name infer_fluxaudio_s_t5clap.yaml
```

**Output:** Audio file saved to `output/` directory.

### Training (Quick Test)

```bash
bash scripts/train_fluxaudio.sh
```

---

## Configuration System

FluxAudio uses a **YAML-only configuration system**. All parameters must be specified in YAML files - command-line arguments cannot override config values (except for Hydra overrides).

### Configuration Hierarchy

#### 1. **Model Configuration** (`config/models/models.yaml`)

Defines model architecture parameters (audio latent space only):

```yaml
fluxaudio_s:
  latent_dim: 20          # VAE latent dimension
  hidden_dim: 448         # Transformer hidden dimension
  depth: 12               # Number of joint attention blocks
  fused_depth: 8          # Number of fused blocks
  num_heads: 7            # Attention heads
  latent_seq_len: 312     # Audio latent sequence length
  mlp_ratio: 4.0
  use_rope: false         # Rotary position embeddings
```

**Note:** Conditioning dimensions (`seq_cond_dim`, `seq_cond_seq_len`, `glob_cond_dim`) are defined in `encoders.yaml`, not here.

#### 2. **Encoder Configuration** (`config/encoders/encoders.yaml`)

Defines conditioning encoder settings using unified naming:

```yaml
cond_encoder_sets:
  t5_clap:  # Example: T5 for seq_cond + CLAP for glob_cond
    # Sequence conditioning encoder (e.g., T5)
    seq_model: "google/flan-t5-large"
    seq_checkpoint: null  # null = trainable, path = frozen pretrained
    seq_cond_seq_len: 77
    seq_cond_dim: 1024
    
    # Global conditioning encoder (e.g., CLAP)
    glob_model: "HTSAT-base"
    glob_checkpoint: "./weights/music_speech_audioset_epoch_15_esc_89.98.pt"
    glob_cond_dim: 512
    
    # Empty string features for classifier-free guidance
    empty_string_paths:
      seq_cond: "./weights/empty_string_t5.pth"
      glob_cond: "./weights/empty_string_clap_c.pth"
```

**Unified Naming Convention:**
- `seq_model` / `glob_model` - Model identifier (HuggingFace path or model name)
- `seq_checkpoint` / `glob_checkpoint` - Checkpoint path (null = trainable encoder)
- `seq_cond_dim` / `glob_cond_dim` - Output dimensions

**Available encoder sets:**
- `clip` - Vision-language aligned (both seq_cond and glob_cond from CLIP)
- `t5` - Pure language understanding (seq_cond and pooled glob_cond from T5)
- `t5_clap` - T5 for seq_cond + CLAP for glob_cond (recommended for audio)
- `t5_clap_cat` - T5 for seq_cond + concatenated (T5 pooled + CLAP) for glob_cond

#### 3. **Dataset Configuration** (`config/data/datasets/*.yaml`)

Example: `song_describer_t5clap.yaml`

```yaml
name: song_describer_t5clap
encoder: t5_clap
audio_encoder: vae_16k

# Latent statistics
latent_mean_path: data/song_describer/latent_mean.pt
latent_std_path: data/song_describer/latent_std.pt

# Path templates
tsv_template: data/song_describer/{split}-memmap-expanded.tsv
npz_dir_template: data/song_describer/{split}-npz-t5-clap

splits:
  train:
    tag: train
  val:
    tag: val
    eval_gt_cache: data/song_describer/val-features
  test:
    tag: test
    eval_gt_cache: data/song_describer/test-features
```

#### 4. **Training Configuration** (`config/train_*.yaml`)

Main training config that references the above:

```yaml
exp_id: FluxAudio_s_t5clap_songdescriber
seed: 14159265

# Model and encoder (references other configs)
model:
  name: fluxaudio_s
  config_path: ./config/models/models.yaml

encoder:
  name: t5_clap
  config_path: ./config/encoders/encoders.yaml

# Data configuration
data:
  primary_dataset_path: ./config/data/datasets/song_describer_t5clap.yaml
  training_datasets:
    - path: ./config/data/datasets/song_describer_t5clap.yaml
      split: train
  validation_dataset:
    path: ./config/data/datasets/song_describer_t5clap.yaml
    split: val

# Training hyperparameters
batch_size: 8
num_iterations: 100000000
learning_rate: 1e-4
cfg_strength: 4.5
null_condition_probability: 0.1  # For classifier-free guidance

# EMA configuration
ema:
  enable: True
  sigma_rels: [0.05, 0.1]
  checkpoint_every: 50
```

#### 5. **Inference Configuration** (`config/infer_*.yaml`)

```yaml
model:
  name: fluxaudio_s
  config_path: ./config/models/models.yaml
  checkpoint: /path/to/checkpoint.pt  # Required!

encoder:
  name: t5_clap
  config_path: ./config/encoders/encoders.yaml

data_dim:
  latent_seq_len: 312
  latent_dim: 20
  glob_cond_dim: 512

# Latent statistics (required!)
latent_mean_path: data/song_describer/latent_mean.pt
latent_std_path: data/song_describer/latent_std.pt

generation:
  prompt: "piano music"
  negative_prompt: ""
  duration: 9.975
  cfg_strength: 4.5
  num_steps: 25
  seed: 42

output_dir: ./output
```

### Hydra Overrides

You can override config values from command line using Hydra syntax:

```bash
python train.py \
    --config-path config \
    --config-name train_fluxaudio_s_t5clap.yaml \
    batch_size=16 \
    learning_rate=5e-5 \
    exp_id=my_experiment
```

---

## Data Preparation

FluxAudio uses **offline pre-extracted features** for efficient training. You need to extract audio latents and text embeddings before training.

### Data Format

Each training sample is stored as an NPZ file containing:
- `mean`: VAE latent mean `[312, 20]` - from audio
- `std`: VAE latent std `[312, 20]` - from audio
- `seq_cond`: Sequence conditioning embeddings `[77, 1024]` - from caption (e.g., T5)
- `glob_cond`: Global conditioning embeddings `[512]` - from caption (e.g., CLAP)

### General Workflow

The data preparation pipeline follows these steps:

#### 1. Prepare Raw Data

Organize your dataset with audio files and corresponding text captions:
```
data/your_dataset/
├── audio/              # Audio files (.wav, .mp3, .flac, etc.)
│   ├── sample1.wav
│   ├── sample2.wav
│   └── ...
└── metadata.csv        # CSV with columns: audio_id, caption
```

#### 2. Create Split TSV Files

Create train/val/test splits in TSV format. Each TSV should contain sample IDs and captions.

**Example output:**
- `train-memmap.tsv` - Training samples
- `val-memmap.tsv` - Validation samples  
- `test-memmap.tsv` - Test samples

**Format:** Tab-separated with columns `id` and `caption`

#### 3. Extract Features

Extract both audio latents and text conditioning embeddings. This step:

1. **Audio processing:**
   - Loads audio files
   - Resamples to target sample rate (e.g., 16kHz)
   - Converts to mono
   - Extracts fixed-duration clips (e.g., 10 seconds)
   - Encodes: audio → mel spectrogram → VAE latents

2. **Text processing:**
   - Encodes captions using your chosen encoder set
   - Generates `seq_cond` embeddings (e.g., from T5)
   - Generates `glob_cond` embeddings (e.g., from CLAP)

3. **Saves NPZ files** containing:
   - `mean`, `std` - VAE latent statistics
   - `seq_cond` - Sequence conditioning embeddings
   - `glob_cond` - Global conditioning embeddings

**Output structure:**
```
data/your_dataset/
├── train-npz-{encoder_name}/
│   ├── 0.npz
│   ├── 1.npz
│   └── ...
├── val-npz-{encoder_name}/
└── test-npz-{encoder_name}/
```

#### 4. Compute Latent Statistics

Compute mean and std for latent normalization from the training set:

**Output:**
- `latent_mean.pt` - Mean of all training latents (shape: `[latent_dim]`)
- `latent_std.pt` - Std of all training latents (shape: `[latent_dim]`)

These are used to normalize latents during training and denormalize during inference.

#### 5. Generate Empty String Features

For classifier-free guidance, generate embeddings for empty text:

**Output:**
- `weights/empty_string_{seq_encoder}.pth` - Empty seq_cond embeddings
- `weights/empty_string_{glob_encoder}.pth` - Empty glob_cond embeddings

These are used during training (null conditioning) and inference (negative prompts).

#### 6. Create Dataset Config

Create `config/datasets/your_dataset_{encoder_name}.yaml`:

```yaml
name: your_dataset_{encoder_name}
encoder: {encoder_name}  # Must match an encoder in encoders.yaml
audio_encoder: vae_16k

latent_mean_path: data/your_dataset/latent_mean.pt
latent_std_path: data/your_dataset/latent_std.pt

tsv_template: data/your_dataset/{split}-memmap.tsv
npz_dir_template: data/your_dataset/{split}-npz-{encoder_name}

splits:
  train:
    tag: train
  val:
    tag: val
    eval_gt_cache: data/your_dataset/val-features
  test:
    tag: test
    eval_gt_cache: data/your_dataset/test-features
```

### Example: Song Describer Dataset

The Song Describer dataset demonstrates this workflow with music generation:
- Uses `t5_clap` encoder (T5 for seq_cond, CLAP for glob_cond)
- See `data/scripts/song_describer/` for dataset-specific preparation scripts
- Config: `config/datasets/song_describer_t5clap.yaml`

---

## Training

### Basic Training

1. **Create/edit training config:**

Edit `config/train_fluxaudio_s_t5clap_yourdata.yaml` to point to your dataset.

2. **Run training:**

```bash
bash scripts/train_fluxaudio.sh
```

Or directly:
```bash
export CUDA_VISIBLE_DEVICES=0
NUM_GPUS=1

torchrun --standalone --nproc_per_node=$NUM_GPUS \
    train.py \
    --config-path config \
    --config-name train_fluxaudio_s_t5clap_yourdata.yaml
```

### Multi-GPU Training

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
NUM_GPUS=4

torchrun --standalone --nproc_per_node=$NUM_GPUS \
    train.py \
    --config-path config \
    --config-name train_fluxaudio_s_t5clap.yaml \
    batch_size=8
```

### Training Outputs

Training creates the following structure:

```
exps/your_experiment_name/
├── checkpoints/           # Regular checkpoints
│   ├── 0001000.pt
│   ├── 0002000.pt
│   └── ...
├── ema_ckpts/            # EMA checkpoints (recommended for inference)
│   ├── 0.050000.pt       # sigma_rel=0.05
│   ├── 0.100000.pt       # sigma_rel=0.1
│   └── ...
├── val_outputs/          # Validation audio samples
├── tensorboard/          # TensorBoard logs
└── .hydra/               # Hydra config snapshots
```

### Key Training Parameters

- `batch_size`: Batch size per GPU (default: 8)
- `learning_rate`: Learning rate (default: 1e-4)
- `num_iterations`: Total training iterations
- `val_interval`: Validation frequency (default: 1000)
- `cfg_strength`: Classifier-free guidance strength (default: 4.5)
- `null_condition_probability`: Probability of null conditioning during training (default: 0.1)

### EMA Checkpoints

FluxAudio uses Exponential Moving Average (EMA) for better generation quality:

- EMA weights are saved separately in `ema_ckpts/`
- Multiple sigma values can be tracked (e.g., 0.05, 0.1)
- **Use EMA checkpoints for inference** (better quality than regular checkpoints)

---

## Inference

### Configuration-Based Inference

**All inference parameters must be in the YAML config file.**

1. **Edit inference config:**

`config/infer_fluxaudio_s_t5clap.yaml`:
```yaml
model:
  checkpoint: /path/to/your/ema_ckpts/0.100000.pt  # Use EMA checkpoint!

generation:
  prompt: "acoustic guitar playing softly"
  negative_prompt: ""
  cfg_strength: 4.5
  num_steps: 25
  seed: 42
```

2. **Run inference:**

```bash
python infer.py \
    --config-path config \
    --config-name infer_fluxaudio_s_t5clap.yaml
```

### Batch Inference

To generate multiple samples, edit the prompt in the config and run multiple times, or modify `infer.py` to loop over a list of prompts.

### Generation Parameters

- `prompt`: Text description of desired audio
- `negative_prompt`: What to avoid (usually empty)
- `cfg_strength`: Guidance strength (higher = more faithful to text, typical: 3.0-7.0)
- `num_steps`: Number of sampling steps (higher = better quality, typical: 25-50)
- `duration`: Audio duration in seconds (default: 9.975)
- `seed`: Random seed for reproducibility

---

## Evaluation

### Configuration-Based Evaluation

1. **Edit evaluation config:**

`config/eval_fluxaudio_s_t5clap.yaml`:
```yaml
model:
  checkpoint: /path/to/checkpoint.pt

evaluation:
  test_set: audiocaps_test
  duration: 10.0

generation:
  cfg_strength: 4.5
  num_steps: 25
```

2. **Run evaluation:**

```bash
python eval.py \
    --config-path config \
    --config-name eval_fluxaudio_s_t5clap.yaml
```

### Evaluation Metrics

The evaluation script generates audio for the test set and can compute:
- Fréchet Audio Distance (FAD)
- Inception Score (IS)
- KL Divergence
- CLAP Score (text-audio alignment)

Metrics are computed using the `av_bench` package.

---

## Model Architecture

### FluxAudio DiT

FluxAudio uses a **Flux-style Diffusion Transformer** with:

1. **Joint Attention Blocks**: Cross-attention between audio latents and text features
2. **Fused Blocks**: Self-attention on audio latents with text conditioning via AdaLN
3. **Flow Matching**: Continuous normalizing flows for generation

### Conditioning Architecture

**Two-level conditioning:**
- **Sequence-level** (`seq_cond`): Sequence embeddings (e.g., T5 `[77, 1024]`) for cross-attention
- **Global-level** (`glob_cond`): Global embeddings (e.g., CLAP `[512]`) for AdaLN modulation

**Note:** Conditioning encoders can be frozen (checkpoint provided) or trainable (checkpoint: null). By default, encoders are frozen and only projection layers and DiT backbone are trained.

### Data Flow

```
Text Input
    ↓
[Conditioning Encoders: seq_model + glob_model]
    ↓
seq_cond [seq_len, seq_dim] + glob_cond [glob_dim]
    ↓
[Projection Layers]
    ↓
[FluxAudio DiT: Joint + Fused Blocks]
    ↓
Flow Prediction
    ↓
[ODE Solver with CFG]
    ↓
Audio Latents [latent_seq_len, latent_dim]
    ↓
[VAE Decoder → Vocoder]
    ↓
Audio Waveform
```

---

## Pretrained Weights

### Required Checkpoints

Place these in `weights/`:

1. **VAE Encoder** (`v1-16.pth`)
   - 16kHz mel-spectrogram VAE
   - Encodes audio to latent space `[312, 20]`

2. **BigVGAN Vocoder** (`best_netG.pt`)
   - Converts mel-spectrograms to waveforms
   - High-quality neural vocoder

3. **Global Conditioning Encoder Checkpoint** (example: `music_speech_audioset_epoch_15_esc_89.98.pt`)
   - For glob_cond (e.g., CLAP for audio-text alignment)
   - Download from encoder-specific repositories

4. **Empty String Features**
   - `empty_string_{seq_encoder}.pth` - Empty seq_cond embeddings
   - `empty_string_{glob_encoder}.pth` - Empty glob_cond embeddings
   - Generated using feature extraction scripts

### Model Checkpoints

Trained FluxAudio checkpoints should be placed in:
- Regular: `exps/your_experiment/checkpoints/`
- EMA (recommended): `exps/your_experiment/ema_ckpts/`

---

## Advanced Configuration Features

### Checkpoint Metadata

Checkpoints now include metadata about encoder configuration, data dimensions, and latent statistics. When loading a checkpoint, you'll see:

```
======================================================================
CHECKPOINT METADATA:
  Model: fluxaudio_s
  Encoder: t5_clap
  Seq Model: google/flan-t5-large
  Glob Model: HTSAT-base
  Seq Cond Dim: 1024
  Glob Cond Dim: 512
  ...
======================================================================
```

This helps prevent configuration mismatches and makes checkpoints self-documenting.

### Configuration Migration

Migrate old encoder configs to new unified naming:

```bash
# Preview changes
python scripts/migrate_config.py --config config/encoders/encoders.yaml --dry-run

# Migrate with backup
python scripts/migrate_config.py --config config/encoders/encoders.yaml --backup
```

### Configuration Validation

Validate encoder configurations before training:

```bash
python -m fluxaudio.utils.config_validator config/encoders/encoders.yaml
```

Validation runs automatically during training and checks:
- Required fields are present
- Types are correct
- Encoder and model configs are compatible
- Checkpoint files exist

**See [CONFIGURATION_GUIDE.md](CONFIGURATION_GUIDE.md) for detailed documentation.**

---

## Tips and Best Practices

### Training

1. **Use EMA checkpoints** for inference - they produce better quality
2. **Start with small batch size** (4-8) and increase if memory allows
3. **Monitor validation samples** regularly to check generation quality
4. **Use mixed precision** (`amp: True`) to save memory
5. **Adjust CFG strength** (3.0-7.0) based on your dataset

### Data Preparation

1. **Ensure consistent audio format** - 16kHz mono for best results
2. **Verify NPZ files** after extraction - check shapes match expected dimensions
3. **Compute latent statistics** from training set only
4. **Use descriptive captions** - quality of text descriptions matters

### Inference

1. **Use EMA checkpoints** with sigma_rel=0.05 or 0.1
2. **Start with cfg_strength=4.5** and adjust based on results
3. **Use 25-50 sampling steps** for good quality
4. **Experiment with prompts** - be specific and descriptive

### Configuration

1. **All parameters in YAML** - no command-line overrides (except Hydra)
2. **Keep encoder config separate** - easier to switch encoders
3. **Use dataset configs** - modular and reusable
4. **Version control your configs** - track experiments properly

---

## Troubleshooting

### Common Issues

**Out of memory during training:**
- Reduce `batch_size`
- Enable `amp: True` (mixed precision)
- Reduce `num_workers`

**Inference produces silence:**
- Check `latent_mean_path` and `latent_std_path` are correct
- Verify checkpoint path is valid
- Ensure using EMA checkpoint, not regular checkpoint

**Poor generation quality:**
- Increase `num_steps` (25 → 50)
- Adjust `cfg_strength` (try 3.0-7.0)
- Use EMA checkpoint instead of regular
- Check if model trained long enough

**Feature extraction fails:**
- Verify audio files are readable
- Check VAE and vocoder checkpoint paths
- Ensure CLAP checkpoint is downloaded
- Try with `--device cpu` if GPU issues

---

## Citation

If you use FluxAudio in your research, please cite:

```bibtex
@software{fluxaudio2024,
  title={FluxAudio: Flow Matching Text-to-Audio Generation},
  author={Li, Xiquan},
  year={2024}
}
```

---

## License

See LICENSE file for details.

---

## Acknowledgments

- Flux architecture inspiration
- LAION-CLAP for audio-text alignment
- BigVGAN for high-quality vocoding
- Hugging Face Transformers for T5
