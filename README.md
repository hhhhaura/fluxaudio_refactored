# FluxAudio: Flow Matching for Text-to-Audio Generation

FluxAudio is a Flux-style flow transformer for text-to-audio generation using standard flow matching objective. This is extracted from the MeanAudio codebase, containing only the FluxAudio (flow matching) components.

## Overview 
FluxAudio uses a latent flow transformer trained with the standard flow matching objective. It is capable of generating high-quality audio with multiple (≥ 25) sampling steps.

## Environmental Setup

**1. Create a new conda environment:**

```bash
conda create -n fluxaudio python=3.11 -y
conda activate fluxaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 --upgrade
```

**2. Install with pip:**

```bash
cd FluxAudio
pip install -e .
```

## Quick Start

To generate audio with the pre-trained model:
```bash 
python demo.py --prompt 'your prompt' --num_steps 25
```

This will automatically download the pre-trained checkpoints from huggingface and generate audio according to your prompt. 
The output audio will be at `FluxAudio/output/`, and the checkpoints will be at `FluxAudio/weights/`.

Alternatively, you can use the inference script:
```bash
python infer.py \
    --variant "fluxaudio_s" \
    --prompt "A dog is barking" \
    --model_path weights/fluxaudio_s_full.pth \
    --output ./output \
    --num_steps 25 \
    --cfg_strength 4.5 \
    --encoder_name t5_clap \
    --duration 10 \
    --use_rope \
    --text_c_dim 512
```

## Model Variants

| Model Name  | Size | Dataset | Objective | Link | 
|---|---|---|---|---|
| FluxAudio-S-Full | 120M | All $^*$ | Flow Matching | [Here](https://huggingface.co/AndreasXi/MeanAudio/blob/main/fluxaudio_s_full.pth)

$^*$: All denotes AudioCaps + WavCaps + AudioSet + VGGSound + LP-MusicCaps-MC + LP-MusicCaps-MTT, forming approximately 3M of audio-text pairs (about 10,000 hours audio data).

## Training

Before training, make sure that all required files from [here](https://huggingface.co/AndreasXi/MeanAudio) are placed in `FluxAudio/weights`. 

### 1. Latent & Text Feature Extraction: 
Extract VAE latents & text encoder embeddings to enable fast and efficient training. See the MeanAudio repository for detailed instructions on data preprocessing.

### 2. Install Validation Packages: 
We rely on [av-benchmark](https://github.com/hkchengrex/av-benchmark) for validation & evaluation. Please install it first before training.

### 3. Train with Flow Matching: 
Use the script below to train a FluxAudio model using the conditional flow matching objective: 
```bash 
bash scripts/train_fluxaudio.sh
```

## Evaluation

Use the evaluation script to evaluate the model:
```bash
bash scripts/eval_fluxaudio.sh 
```

## Citation

```bibtex
@article{li2025meanaudio,
  title={MeanAudio: Fast and Faithful Text-to-Audio Generation with Mean Flows},
  author={Li, Xiquan and Liu, Junxi and Liang, Yuzhe and Niu, Zhikang and Chen, Wenxi and Chen, Xie},
  journal={arXiv preprint arXiv:2508.06098},
  year={2025}
}
```

## Acknowledgement

This codebase is extracted from [MeanAudio](https://github.com/xiquan-li/MeanAudio). Many thanks to:
- [MMAudio](https://github.com/hkchengrex/MMAudio) for the MMDiT code and training & inference structure
- [Make-An-Audio 2](https://github.com/bytedance/Make-An-Audio-2) BigVGAN Vocoder and the VAE
- [av-benchmark](https://github.com/hkchengrex/av-benchmark) for benchmarking results
