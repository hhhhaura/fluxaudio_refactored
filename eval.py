import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import logging
from argparse import ArgumentParser
from pathlib import Path
import torch
import torchaudio
from fluxaudio.eval_utils import (ModelConfig, all_model_cfg, generate_fm, setup_eval_logging)
from fluxaudio.model.flow_matching import FlowMatching
from fluxaudio.model.networks import FluxAudio, get_flux_audio
from fluxaudio.model.utils.features_utils import FeaturesUtils
from av_bench.evaluate import evaluate
from av_bench.extract import extract
from tqdm import tqdm

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
log = logging.getLogger()


@torch.inference_mode()
def main():
    setup_eval_logging()

    parser = ArgumentParser()
    parser.add_argument('--variant',
                        type=str,
                        default='fluxaudio_s',
                        help='fluxaudio_s')
    
    parser.add_argument('--audio_path', type=str, help='Input audio', default='')
    parser.add_argument('--duration', type=float, default=9.975)
    parser.add_argument('--cfg_strength', type=float, default=4.5)
    parser.add_argument('--num_steps', type=int, default=25)

    parser.add_argument('--output', type=Path, help='Output directory', default='./output')
    parser.add_argument('--seed', type=int, help='Random seed', default=42)
    parser.add_argument('--full_precision', action='store_true')
    parser.add_argument('--model_path', type=str, help='Ckpt path of trained model')
    parser.add_argument('--encoder_name', choices=['clip', 't5', 't5_clap'], type=str, help='text encoder name')
    parser.add_argument('--use_rope', action='store_true', help='Whether or not use position embedding for model')
    parser.add_argument('--text_c_dim', type=int, default=512)
    parser.add_argument('--test_set', type=str, default='audiocaps_test')
    parser.add_argument('--gt_cache', type=str, help='Ground truth cache path')
    args = parser.parse_args()
    
    if args.variant not in all_model_cfg:
        raise ValueError(f'Unknown model variant: {args.variant}')
    model: ModelConfig = all_model_cfg[args.variant]
    seq_cfg = model.seq_cfg  

    output_dir: Path = args.output.expanduser()
    seed: int = args.seed
    num_steps: int = args.num_steps
    duration: float = args.duration
    cfg_strength: float = args.cfg_strength

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float32 if args.full_precision else torch.bfloat16

    output_dir.mkdir(parents=True, exist_ok=True)
    net: FluxAudio = get_flux_audio(model.model_name, 
                                    use_rope=args.use_rope, 
                                    text_c_dim=args.text_c_dim).to(device, dtype).eval() 
    net.load_weights(torch.load(args.model_path, map_location=device, weights_only=True))
    log.info(f'Loaded weights from {args.model_path}')

    rng = torch.Generator(device=device)
    rng.manual_seed(seed)
    fm = FlowMatching(min_sigma=0, inference_mode='euler', num_steps=num_steps)

    feature_utils = FeaturesUtils(tod_vae_ckpt=model.vae_path,
                                  enable_conditions=True,
                                  encoder_name=args.encoder_name, 
                                  mode=model.mode,
                                  bigvgan_vocoder_ckpt=model.bigvgan_16k_path,
                                  need_vae_encoder=False)
    feature_utils = feature_utils.to(device, dtype).eval()

    seq_cfg.duration = duration
    net.update_seq_lengths(seq_cfg.latent_seq_len)

    log.info(f'Evaluating on {args.test_set}')
    log.info(f'Output directory: {output_dir}')
    log.info(f'Number of steps: {num_steps}')
    log.info(f'CFG strength: {cfg_strength}')

    log.info('Evaluation completed')


if __name__ == '__main__':
    main()
