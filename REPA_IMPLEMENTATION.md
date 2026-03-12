# REPA Implementation Guide

## Overview

REPA (Reward-weighted Prioritized Experience Replay for Audio) has been implemented as a tweakable training feature. This document explains the implementation and how to use it.

## Architecture

### 1. REPA Projection Head (in `fluxaudio/model/networks.py`)

The projection head extracts reward embeddings from hidden states:

```
z_s = Linear(SiLU(Linear(h_s)))
```

- Input: Hidden states `h_s` from transformer blocks (mean-pooled over sequence)
- Output: Reward embedding `z_s` of dimension `repa_dim` (default: 512)
- Location: Added to `FluxAudio` class as `self.repa_proj`

### 2. REPA Loss Function (in `fluxaudio/model/flow_matching.py`)

Cosine similarity loss between predicted and target embeddings:

```
L_REPA = 1 - (z_s · z_t) / (||z_s|| ||z_t||)
```

- `z_s`: Predicted reward embeddings from model
- `z_t`: Target reward embeddings from dataset (precomputed)

### 3. Time-dependent Weighting (in `fluxaudio/model/flow_matching.py`)

Weights REPA loss based on diffusion timestep:

```
w(t) = λ * (1 - t)^α
```

- `λ` (lambda_repa): Scaling factor (default: 1.0)
- `α` (alpha): Power factor - higher values give more weight to early timesteps (default: 2.0)
- Early timesteps (t→0) get higher weight, late timesteps (t→1) get lower weight

### 4. Combined Loss

Total training loss:

```
Total Loss = Flow Matching Loss + repa_weight * w(t) * L_REPA
```

## Configuration

### Model Configuration (`config/models/models.yaml`)

Add to your model config:

```yaml
fluxaudio_s_rope:
  # ... existing params ...
  enable_repa: true   # Enable REPA projection head
  repa_dim: 512       # Dimension of reward embeddings
```

### Training Configuration (`config/train_*.yaml`)

Add REPA hyperparameters:

```yaml
repa:
  enable: true          # Enable REPA training
  lambda_repa: 1.0      # λ: scaling factor for time weighting
  alpha: 2.0            # α: power factor (higher = more weight on early timesteps)
  repa_weight: 0.1      # Weight for REPA loss term
```

## Data Requirements

### Target Embeddings (`z_t`)

To use REPA, your dataset must provide target reward embeddings. These should be precomputed and stored in your NPZ files.

**Option 1: Add to existing NPZ files**

Add a `z_t` field to your NPZ files during feature extraction:

```python
# In your feature extraction script
np.savez(
    output_path,
    a_mean=latent_mean,
    a_std=latent_std,
    seq_cond=text_embedding,
    glob_cond=global_embedding,
    z_t=reward_embedding  # Add this field [repa_dim]
)
```

**Option 2: Separate NPZ directory**

Store REPA embeddings in a separate directory and load them in the dataset:

```yaml
# In dataset config
splits:
  train:
    tag: train
    repa_npz_dir: data/your_dataset/train-repa-embeddings  # Directory with z_t NPZ files
```

### Computing Target Embeddings

You need to precompute `z_t` embeddings for your dataset. Common approaches:

1. **Audio quality metrics**: Use pretrained models (e.g., CLAP, PANNs) to extract quality/reward embeddings
2. **Human ratings**: If you have human preference scores, train a reward model
3. **Self-supervised**: Use your own model's embeddings from a pretrained checkpoint

Example script structure:

```python
import torch
import numpy as np
from your_reward_model import RewardModel

model = RewardModel()  # Your choice of reward model
model.eval()

for audio_file in dataset:
    audio = load_audio(audio_file)
    with torch.no_grad():
        z_t = model.extract_embedding(audio)  # [repa_dim]
    
    # Save to NPZ
    np.savez(f"output/{audio_id}.npz", z_t=z_t.cpu().numpy())
```

### Dataset Loader Modification

The dataset loader in `fluxaudio/data/extracted_audio.py` needs to load `z_t`:

```python
def __getitem__(self, idx):
    npz_path = f'{self.npz_dir}/{self.ids[idx]}.npz'
    data = np.load(npz_path)
    
    out_dict = {
        'a_mean': torch.from_numpy(data['a_mean']),
        'a_std': torch.from_numpy(data['a_std']),
        'seq_cond': torch.from_numpy(data['seq_cond']),
        'glob_cond': torch.from_numpy(data['glob_cond']),
        'id': self.ids[idx]
    }
    
    # Load REPA target embedding if available
    if 'z_t' in data:
        out_dict['z_t'] = torch.from_numpy(data['z_t'])
    elif self.repa_npz_dir is not None:
        repa_path = f'{self.repa_npz_dir}/{self.ids[idx]}.npz'
        repa_data = np.load(repa_path)
        out_dict['z_t'] = torch.from_numpy(repa_data['z_t'])
    
    return out_dict
```

## Usage

### Training with REPA

1. **Prepare target embeddings** for your dataset
2. **Enable REPA in model config**:
   ```bash
   python train.py model.enable_repa=true model.repa_dim=512
   ```
3. **Enable REPA in training config**:
   ```bash
   python train.py repa.enable=true repa.lambda_repa=1.0 repa.alpha=2.0 repa.repa_weight=0.1
   ```

### Training without REPA

Default behavior - just don't enable REPA:

```bash
python train.py model.enable_repa=false repa.enable=false
```

### Inference

**Q: Does REPA need to be loaded during inference?**

**A: No, for standard audio generation.** The REPA projection head is only used during training. For inference:

- The model will load normally with `enable_repa=true` in the checkpoint
- The REPA head exists but is not used during sampling
- No `z_t` embeddings are needed

**Optional**: If you want to use REPA embeddings for guidance or evaluation, you can:
- Extract embeddings: `z_s = model.extract_repa_embedding(hidden_states)`
- Use them for sample ranking or filtering

## Logging

When REPA is enabled, additional metrics are logged:

- `repa_loss`: Mean REPA cosine similarity loss
- `repa_time_weight`: Mean time-dependent weight w(t)
- These appear in TensorBoard and WandB

## Hyperparameter Tuning

### `lambda_repa` (λ)
- Controls overall strength of time weighting
- Higher = stronger emphasis on timestep-dependent weighting
- Recommended range: 0.5 - 2.0

### `alpha` (α)
- Controls how quickly weight decreases with timestep
- Higher = more aggressive weighting toward early timesteps
- Recommended range: 1.0 - 4.0
- α=1.0: Linear decay
- α=2.0: Quadratic decay (default)

### `repa_weight`
- Weight of REPA loss relative to flow matching loss
- Higher = more influence from reward signal
- Recommended range: 0.01 - 0.5
- Start small (0.1) and increase if needed

## Implementation Files

- `fluxaudio/model/networks.py`: REPA projection head
- `fluxaudio/model/flow_matching.py`: REPA loss and weighting functions
- `fluxaudio/runner_flowmatching.py`: Training integration
- `config/models/models.yaml`: Model architecture config
- `config/train_*.yaml`: Training hyperparameters

## Example: Full Training Command

```bash
python train.py \
  --config-name train_mini_rope_test \
  model.enable_repa=true \
  model.repa_dim=512 \
  repa.enable=true \
  repa.lambda_repa=1.0 \
  repa.alpha=2.0 \
  repa.repa_weight=0.1
```
