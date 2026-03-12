import json
import logging
import os
import random

import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, open_dict
from tqdm import tqdm

from fluxaudio.data.data_setup import setup_test_datasets
from fluxaudio.runner_flowmatching import RunnerFlowMatching
from fluxaudio.utils.dist_utils import info_if_rank_zero
from fluxaudio.utils.logger import TensorboardLogger
import torch.distributed as distributed

local_rank = int(os.environ['LOCAL_RANK'])
world_size = int(os.environ['WORLD_SIZE'])


def sample(cfg: DictConfig):
    # initial setup
    num_gpus = world_size
    run_dir = HydraConfig.get().run.dir  # ./output/$exp_name

    # wrap python logger with a tensorboard logger
    log = TensorboardLogger(cfg.exp_id,
                            run_dir,
                            logging.getLogger(),
                            is_rank0=(local_rank == 0),
                            enable_email=cfg.enable_email and not cfg.debug)

    info_if_rank_zero(log, f'All configuration: {cfg}')
    info_if_rank_zero(log, f'Number of GPUs detected: {num_gpus}')

    # cuda setup
    torch.cuda.set_device(local_rank)
    torch.backends.cudnn.benchmark = cfg.cudnn_benchmark

    # number of dataloader workers
    info_if_rank_zero(log, f'Number of dataloader workers (per GPU): {cfg.num_workers}')

    # Set seeds to ensure the same initialization
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    # setting up configurations
    info_if_rank_zero(log, f'Configuration: {cfg}')
    info_if_rank_zero(log, f'Batch size (per GPU): {cfg.eval_batch_size}')

    # Load latent statistics (required for proper normalization/denormalization)
    latent_mean, latent_std = torch.load(cfg.data.latent_mean), torch.load(cfg.data.latent_std)
    info_if_rank_zero(log, f'Loaded latent_mean from {cfg.data.latent_mean}')
    info_if_rank_zero(log, f'Loaded latent_std from {cfg.data.latent_std}')

    # construct the trainer
    if not cfg.use_repa: 
        if not cfg.use_meanflow:
            runner = RunnerFlowMatching(cfg, log=log, run_path=run_dir, for_training=False,
                                       latent_mean=latent_mean, latent_std=latent_std).enter_val()
        else:
            runner = RunnerMeanFlow(cfg, log=log, run_path=run_dir, for_training=False,
                                   latent_mean=latent_mean, latent_std=latent_std).enter_val()
    else: 
        raise NotImplementedError('REPA is not supported yet')
        runner = RunnerAT_REPA(cfg, log=log, run_path=run_dir, for_training=False,
                              latent_mean=latent_mean, latent_std=latent_std).enter_val()

    ## Load checkpoint for final eval - prefer EMA if available, otherwise use latest checkpoint
    weights = runner.get_final_ema_weight_path()
    if weights is not None:
        info_if_rank_zero(log, f'Loading EMA weights: {weights}')
        runner.load_weights(weights)
    else:
        info_if_rank_zero(log, 'No EMA weights found, trying latest checkpoint...')
        checkpoint_path = runner.get_latest_checkpoint_path()
        if checkpoint_path is not None:
            info_if_rank_zero(log, f'Loading checkpoint: {checkpoint_path}')
            runner.load_weights(checkpoint_path)
        else:
            info_if_rank_zero(log, 'WARNING: No checkpoint found! Using randomly initialized weights.')
            info_if_rank_zero(log, 'This will produce garbage output. Make sure training completed successfully.')

    # setup datasets
    dataset, sampler, loader = setup_test_datasets(cfg)
    
    # Load test dataset config for evaluation (similar to train.py validation setup)
    from fluxaudio.data.data_setup import load_dataset_config, expand_dataset_config
    test_dataset_info = cfg.data.test_dataset
    test_dataset_cfg = load_dataset_config(test_dataset_info['path'])
    test_expanded = expand_dataset_config(test_dataset_cfg)
    test_split_name = test_dataset_info.get('split', 'test')
    test_split_cfg = test_expanded[test_split_name]
    
    # Map config keys to expected names
    data_cfg = DictConfig({
        'tag': test_split_cfg['tag'],
        'output_subdir': test_split_cfg['eval_output_subdir'],
        'gt_cache': test_split_cfg['eval_gt_cache'],
    })
    
    with open_dict(data_cfg):
        if cfg.get('output_name') is not None:
            # append to the tag
            data_cfg.tag = f'{data_cfg.tag}-{cfg.output_name}'

    # loop
    audio_path = None
    for curr_iter, data in enumerate(tqdm(loader)):
        new_audio_path = runner.inference_pass(data, curr_iter, data_cfg)  # generate audio
        if audio_path is None:
            audio_path = new_audio_path
        # Note: Each batch may create different subdirectories (e.g., 000000000/, 000000001/)
        # We use the first path's parent directory for evaluation

    distributed.barrier()  # waiting till all processes finish generation
    info_if_rank_zero(log, f'Inference completed. Audio path: {audio_path}')
    output_metrics = runner.eval(audio_path, curr_iter, data_cfg)

    if local_rank == 0:
        # write the output metrics to run_dir
        output_metrics_path = os.path.join(run_dir, f'{data_cfg.tag}-output_metrics.json')
        with open(output_metrics_path, 'w') as f:
            json.dump(output_metrics, f, indent=4)
        print(f"Results saved in {output_metrics_path}")
