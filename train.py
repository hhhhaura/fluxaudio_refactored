import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import logging
import math
import random
from datetime import timedelta
from pathlib import Path
from tqdm import tqdm
import hydra
import numpy as np
import torch
import torch.distributed as distributed
from hydra import compose
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, open_dict
from torch.distributed.elastic.multiprocessing.errors import record

from fluxaudio.data.data_setup import setup_training_datasets, setup_val_datasets
from fluxaudio.model.sequence_config import CONFIG_16K, CONFIG_44K
from fluxaudio.runner_flowmatching import RunnerFlowMatching
from fluxaudio.sample import sample
from fluxaudio.utils.dist_utils import info_if_rank_zero, local_rank, world_size
from fluxaudio.utils.logger import TensorboardLogger
from fluxaudio.utils.synthesize_ema import synthesize_ema
import os
import wandb

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# VRAM reservation: Set environment variable for PyTorch memory allocator
# This helps with memory fragmentation but doesn't guarantee constant VRAM usage
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512,expandable_segments:True'

log = logging.getLogger()


def distributed_setup():
    distributed.init_process_group(backend="nccl", timeout=timedelta(hours=2))
    log.info(f'Initialized: local_rank={local_rank}, world_size={world_size}')
    return local_rank, world_size


@record
@hydra.main(version_base='1.3.2', config_path='config', config_name='train_fluxaudio_s_t5clap.yaml')
def train(cfg: DictConfig):
    
    # debug setting
    if cfg.get("debug", False): 
        import debugpy
        if "RANK" not in os.environ or int(os.environ["RANK"]) == 0:
            debugpy.listen(6665) 
            print(f'Waiting for debugger attach (rank {os.environ["RANK"]})...')
            debugpy.wait_for_client()  

    # initial setup
    torch.cuda.set_device(local_rank)
    torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
    distributed_setup()
    num_gpus = world_size
    run_dir = HydraConfig.get().run.dir

    # Load and merge all configs (data, model, encoder) if config_path is specified
    import yaml
    from fluxaudio.utils.config_validator import EncoderConfigValidator, validate_model_encoder_compatibility
    
    # Load latent stats from primary dataset config
    if hasattr(cfg.data, 'primary_dataset_path') and cfg.data.primary_dataset_path:
        from fluxaudio.data.data_setup import load_dataset_config
        
        primary_dataset_cfg = load_dataset_config(cfg.data.primary_dataset_path)
        
        with open_dict(cfg):
            # Load latent statistics from dataset config
            # Preserve command-line overrides by only setting keys that don't exist
            if 'latent_mean_path' in primary_dataset_cfg and 'latent_mean' not in cfg.data:
                cfg.data.latent_mean = primary_dataset_cfg['latent_mean_path']
            if 'latent_std_path' in primary_dataset_cfg and 'latent_std' not in cfg.data:
                cfg.data.latent_std = primary_dataset_cfg['latent_std_path']
    
    # Load and merge model config
    if not (hasattr(cfg.model, 'config_path') and cfg.model.config_path):
        raise ValueError("cfg.model.config_path must be specified")
    
    with open(cfg.model.config_path, 'r') as f:
        model_configs = yaml.safe_load(f)
    
    if cfg.model.name not in model_configs:
        raise ValueError(f"Model '{cfg.model.name}' not found in {cfg.model.config_path}")
    
    model_config = model_configs[cfg.model.name]
    
    # Load and merge encoder config
    if not (hasattr(cfg.encoder, 'config_path') and cfg.encoder.config_path):
        raise ValueError("cfg.encoder.config_path must be specified")
    
    with open(cfg.encoder.config_path, 'r') as f:
        encoder_configs = yaml.safe_load(f)
    
    if 'cond_encoder_sets' not in encoder_configs:
        raise ValueError(f"'cond_encoder_sets' not found in {cfg.encoder.config_path}")
    
    if cfg.encoder.name not in encoder_configs['cond_encoder_sets']:
        raise ValueError(f"Encoder '{cfg.encoder.name}' not found in {cfg.encoder.config_path}")
    
    encoder_config = encoder_configs['cond_encoder_sets'][cfg.encoder.name]
    
    # Merge model and encoder configs into cfg
    with open_dict(cfg):
        # Merge all model config fields into cfg.model
        # Preserve command-line overrides by only setting keys that don't exist
        for key, value in model_config.items():
            if key not in cfg.model:
                cfg.model[key] = value
        
        # Merge all encoder config fields into cfg.encoder
        # Preserve command-line overrides by only setting keys that don't exist
        for key, value in encoder_config.items():
            if key not in cfg.encoder:
                cfg.encoder[key] = value
        
        # Merge audio encoder checkpoints if available
        if 'audio_encoders' in encoder_configs:
            cfg.audio_encoders = encoder_configs['audio_encoders']
        
        # Create cfg.data_dim by merging model and encoder configs
        if not hasattr(cfg, 'data_dim'):
            cfg.data_dim = {}
        
        # Get latent_dim and latent_seq_len from model config
        if 'latent_dim' not in model_config:
            raise ValueError(f"'latent_dim' not found in model config for {cfg.model.name}")
        if 'latent_seq_len' not in model_config:
            raise ValueError(f"'latent_seq_len' not found in model config for {cfg.model.name}")
        
        cfg.data_dim.latent_dim = model_config['latent_dim']
        cfg.data_dim.latent_seq_len = model_config['latent_seq_len']
        
        # Get conditioning dimensions from encoder config
        if 'seq_cond_dim' not in encoder_config:
            raise ValueError(f"'seq_cond_dim' not found in encoder config for {cfg.encoder.name}")
        if 'seq_cond_seq_len' not in encoder_config:
            raise ValueError(f"'seq_cond_seq_len' not found in encoder config for {cfg.encoder.name}")
        if 'glob_cond_dim' not in encoder_config:
            raise ValueError(f"'glob_cond_dim' not found in encoder config for {cfg.encoder.name}")
        
        cfg.data_dim.seq_cond_dim = encoder_config['seq_cond_dim']
        cfg.data_dim.seq_cond_seq_len = encoder_config['seq_cond_seq_len']
        cfg.data_dim.glob_cond_dim = encoder_config['glob_cond_dim']
    
    # Validate encoder configuration
    if local_rank == 0:
        print(f'Validating encoder configuration: {cfg.encoder.name}')
    validator = EncoderConfigValidator(strict=True)
    validator.validate_encoder_config(cfg.encoder.name, encoder_config)
    
    # Validate model-encoder compatibility
    compatibility_issues = validate_model_encoder_compatibility(
        model_config=model_config,
        encoder_config=encoder_config,
        data_dim_config=dict(cfg.data_dim)
    )
    if compatibility_issues:
        error_msg = "Configuration compatibility errors:\n" + "\n".join(f"  - {issue}" for issue in compatibility_issues)
        raise ValueError(error_msg)

    # patch data dim
    seq_cfg = CONFIG_16K  # we only support 16k for now
    with open_dict(cfg):
        cfg.data_dim.latent_seq_len = seq_cfg.latent_seq_len  # update sequence config here

    # wrap python logger with a tensorboard logger
    log = TensorboardLogger(cfg.exp_id,
                            run_dir,
                            logging.getLogger(),
                            is_rank0=(local_rank == 0),
                            enable_email=cfg.enable_email and not cfg.debug)

    info_if_rank_zero(log, f'All configuration: {cfg}')
    info_if_rank_zero(log, f'Number of GPUs detected: {num_gpus}')

    # number of dataloader workers
    info_if_rank_zero(log, f'Number of dataloader workers (per GPU): {cfg.num_workers}')

    # Set seeds to ensure the same initialization
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    # setting up configurations
    info_if_rank_zero(log, f'Training configuration: {cfg}')
    cfg.batch_size //= num_gpus
    info_if_rank_zero(log, f'Batch size (per GPU): {cfg.batch_size}')  

    # determine time to change max skip
    total_iterations = cfg['num_iterations']

    # setup datasets
    dataset, sampler, loader = setup_training_datasets(cfg)
    info_if_rank_zero(log, f'Number of training samples: {len(dataset)}')
    info_if_rank_zero(log, f'Number of training batches: {len(loader)}')

    val_dataset, val_loader, eval_loader = setup_val_datasets(cfg)  # same dataset (val_dataset) but with different dataloader
    info_if_rank_zero(log, f'Number of val samples: {len(val_dataset)}')
    
    # Load validation dataset config for evaluation
    from fluxaudio.data.data_setup import load_dataset_config, expand_dataset_config
    val_dataset_info = cfg.data.validation_dataset
    val_dataset_cfg = load_dataset_config(val_dataset_info['path'])
    val_expanded = expand_dataset_config(val_dataset_cfg)
    val_split_name = val_dataset_info.get('split', 'val')
    val_split_cfg = val_expanded[val_split_name]
    # Map config keys to expected names
    val_cfg = DictConfig({
        'tag': val_split_cfg['tag'],
        'output_subdir': val_split_cfg['eval_output_subdir'],
        'gt_cache': val_split_cfg['eval_gt_cache'],
    }) 

    # compute and set mean and std
    latent_mean = torch.load(cfg.data.latent_mean, weights_only=True).float()
    latent_std = torch.load(cfg.data.latent_std, weights_only=True).float()

    # construct the trainer (FluxAudio only uses FlowMatching)
    trainer = RunnerFlowMatching(cfg,
                                 log=log,
                                 run_path=run_dir,
                                 for_training=True,
                                 latent_mean=latent_mean,
                                 latent_std=latent_std).enter_train()

    eval_rng_clone = trainer.rng.graphsafe_get_state()

    # load previous checkpoint if needed
    if cfg['checkpoint'] is not None:
        curr_iter = trainer.load_checkpoint(cfg['checkpoint'])
        cfg['checkpoint'] = None
        info_if_rank_zero(log, 'Model checkpoint loaded!')
    else:
        # if run_dir exists, load the latest checkpoint
        checkpoint = trainer.get_latest_checkpoint_path()
        if checkpoint is not None:
            curr_iter = trainer.load_checkpoint(checkpoint)
            info_if_rank_zero(log, 'Latest checkpoint loaded!')
        else:
            # load previous network weights if needed
            curr_iter = 0
            if cfg['weights'] is not None:
                info_if_rank_zero(log, 'Loading weights from the disk')
                trainer.load_weights(cfg['weights'])
                cfg['weights'] = None
            else: 
                info_if_rank_zero(log, 'No checkpoint or weights found, starting from scratch')

    # determine max epoch
    total_epoch = math.ceil(total_iterations / len(loader))
    current_epoch = curr_iter // len(loader)
    info_if_rank_zero(log, f'We will approximately use {total_epoch - current_epoch} epochs.')

    # training loop
    try:
        # Need this to select random bases in different workers
        np.random.seed(np.random.randint(2**30 - 1) + local_rank * 1000)
        while curr_iter < total_iterations:
            # Crucial for randomness!
            sampler.set_epoch(current_epoch)  # guarantee each epoch has different shuffling
            current_epoch += 1
            log.debug(f'Current epoch: {current_epoch}')

            trainer.enter_train()
            trainer.log.data_timer.start()
            for data in loader:
                trainer.train_pass(data, curr_iter)

                if (curr_iter + 1) % cfg.val_interval == 0:  
                    # swap into a eval rng state, i.e., use the same seed for every validation pass
                    train_rng_snapshot = trainer.rng.graphsafe_get_state()
                    trainer.rng.graphsafe_set_state(eval_rng_clone)
                    info_if_rank_zero(log, f'Iteration {curr_iter}: validating')
                    total_loss = 0
                    n = 0
                    for data in tqdm(val_loader):
                        n += 1
                        mean_loss = trainer.validation_pass(data, curr_iter) 
                        total_loss += mean_loss

                    total_loss /= n
                    if cfg.use_wandb and local_rank == 0: 
                        wandb.log({"val/loss": total_loss}, step=curr_iter)

                    distributed.barrier()
                    trainer.val_integrator.finalize('val', curr_iter, ignore_timer=True)
                    trainer.rng.graphsafe_set_state(train_rng_snapshot)
                    
                    # Clear GPU cache after validation to free memory before training
                    torch.cuda.empty_cache()

                if (curr_iter + 1) % cfg.eval_interval == 0:
                    save_eval = (curr_iter + 1) % cfg.save_eval_interval == 0
                    train_rng_snapshot = trainer.rng.graphsafe_get_state()
                    trainer.rng.graphsafe_set_state(eval_rng_clone)
                    info_if_rank_zero(log, f'Iteration {curr_iter}: inference')
                    for data in tqdm(eval_loader):
                        audio_path = trainer.inference_pass(data,
                                                            curr_iter,
                                                            val_cfg,  
                                                            save_eval=save_eval)  # path to audio files generated
                    distributed.barrier()
                    trainer.rng.graphsafe_set_state(train_rng_snapshot)
                    
                    # Aggressive memory cleanup before eval
                    torch.cuda.empty_cache()
                    distributed.barrier()
                    
                    trainer.eval(audio_path, curr_iter, val_cfg)   # av-bench eval
                    
                    # Clear GPU cache after inference/eval to free memory before training
                    distributed.barrier()
                    torch.cuda.empty_cache()
                    
                    # Explicitly enter training mode after eval
                    trainer.enter_train()

                curr_iter += 1

                if curr_iter >= total_iterations:
                    break

    except Exception as e:
        log.error(f'Error occurred at iteration {curr_iter}!')
        log.critical(e.message if hasattr(e, 'message') else str(e))
        raise
    finally:
        if not cfg.debug:
            trainer.save_checkpoint(curr_iter)  # finally will always be called
            trainer.save_weights(curr_iter)

    # Inference pass
    del trainer
    torch.cuda.empty_cache()

    # Synthesize EMA (only if enabled)
    if cfg.ema.enable:
        if local_rank == 0:
            log.info(f'Synthesizing EMA with sigma={cfg.ema.default_output_sigma}')
            ema_sigma = cfg.ema.default_output_sigma
            state_dict = synthesize_ema(cfg, ema_sigma, step=None)
            save_dir = Path(run_dir) / f'{cfg.exp_id}_ema_final.pth'
            torch.save(state_dict, save_dir)
            log.info(f'Synthesized EMA saved to {save_dir}!')
        distributed.barrier()
    else:
        if local_rank == 0:
            log.info('EMA disabled, skipping EMA synthesis')
        distributed.barrier()

    log.info(f'Evaluation: {cfg}')  
    sample(cfg)  
 
    # clean-up
    log.complete()
    distributed.barrier()
    distributed.destroy_process_group()


if __name__ == '__main__':
    train()
