import logging
import random
from pathlib import Path
from typing import List

import numpy as np
import torch
import yaml
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.dataloader import default_collate
from torch.utils.data.distributed import DistributedSampler

from fluxaudio.data.extracted_audio import ExtractedAudio
from fluxaudio.data.mm_dataset import MultiModalDataset
from fluxaudio.utils.dist_utils import local_rank

log = logging.getLogger()


# Re-seed randomness every time we start a worker
def worker_init_fn(worker_id: int):
    worker_seed = torch.initial_seed() % (2**31) + worker_id + local_rank * 1000
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    log.debug(f'Worker {worker_id} re-seeded with seed {worker_seed} in rank {local_rank}')


def load_dataset_config(dataset_path: str) -> dict:
    """Load a single dataset configuration from YAML file.
    
    Args:
        dataset_path: Path to dataset config file (e.g., 'config/data/datasets/audiocaps_t5clap.yaml')
    
    Returns:
        Dataset configuration dictionary
    """
    with open(dataset_path, 'r') as f:
        return yaml.safe_load(f)


def expand_dataset_config(dataset_cfg: dict) -> dict:
    """Expand dataset config with templates into split-specific configs.
    
    Args:
        dataset_cfg: Dataset configuration with templates
    
    Returns:
        Dictionary mapping split names to their configurations
    """
    expanded = {}
    
    # Check if using templates or explicit splits
    if 'tsv_template' in dataset_cfg and 'npz_dir_template' in dataset_cfg:
        # Template-based: expand for each split
        for split_name, split_cfg in dataset_cfg.get('splits', {}).items():
            expanded[split_name] = {
                'tsv': dataset_cfg['tsv_template'].replace('{split}', split_name),
                'npz_dir': dataset_cfg['npz_dir_template'].replace('{split}', split_name),
                'tag': split_cfg.get('tag', split_name),
                'eval_gt_cache': split_cfg.get('eval_gt_cache'),
                'eval_output_subdir': split_cfg.get('eval_output_subdir'),
                'repa_npz_dir': split_cfg.get('repa_npz_dir'),
            }
    elif 'subsets' in dataset_cfg:
        # Subset-based (e.g., WavCaps): each subset is a separate config
        for subset_name, subset_cfg in dataset_cfg['subsets'].items():
            expanded[subset_name] = {
                'tsv': subset_cfg['tsv'],
                'npz_dir': subset_cfg['npz_dir'],
                'tag': subset_cfg.get('tag', subset_name),
                'eval_gt_cache': subset_cfg.get('eval_gt_cache'),
                'eval_output_subdir': subset_cfg.get('eval_output_subdir'),
                'repa_npz_dir': subset_cfg.get('repa_npz_dir'),
            }
    
    return expanded


def load_audio_data(cfg: DictConfig, split_cfg: dict) -> Dataset:
    """Load audio dataset from split configuration.
    
    Args:
        cfg: Global config
        split_cfg: Split-specific configuration from expanded dataset config
    
    Returns:
        ExtractedAudio dataset
    """
    dataset = ExtractedAudio(
        tsv_path=split_cfg['tsv'],
        concat_cond=cfg.concat_cond,
        data_dim=cfg.data_dim,
        npz_dir=split_cfg['npz_dir'],
        repa_npz_dir=split_cfg['repa_npz_dir'],
        exclude_cls=cfg.get('exclude_cls', False),
        repa_version=cfg.get('repa_version', 1)
    )
    return dataset


def setup_training_datasets(cfg: DictConfig) -> tuple[Dataset, DistributedSampler, DataLoader]:
    """Setup training datasets from dataset config paths.
    
    Loads datasets specified in cfg.data.training_datasets.
    """
    training_datasets = cfg.data.get('training_datasets', [])
    oversample_rates = cfg.data.get('oversample_rates', {})
    
    if not training_datasets:
        raise ValueError("No training_datasets specified in config.data")
    
    log.info(f"Loading training datasets: {training_datasets}")
    log.info(f"Oversample rates: {oversample_rates}")
    
    audio_datasets = []
    
    for dataset_info in training_datasets:
        # dataset_info format: {path: '...', split: 'train'}
        dataset_path = dataset_info['path']
        split_name = dataset_info.get('split', 'train')
        
        # Load and expand dataset config
        dataset_cfg = load_dataset_config(dataset_path)
        expanded_splits = expand_dataset_config(dataset_cfg)
        
        if split_name not in expanded_splits:
            log.warning(f"Split {split_name} not found in {dataset_path}, skipping")
            continue
        
        split_cfg = expanded_splits[split_name]
        dataset = load_audio_data(cfg, split_cfg)
        
        # Apply oversampling
        dataset_name = dataset_cfg['name']
        oversample_rate = oversample_rates.get(dataset_name, 1)
        audio_datasets.extend([dataset] * oversample_rate)
        
        log.info(f"Loaded {dataset_name}/{split_name} with oversample rate {oversample_rate}")
    
    if not audio_datasets:
        raise ValueError("No training datasets loaded successfully")
    
    dataset = MultiModalDataset([], audio_datasets)
    log.info(f"Total training datasets loaded: {len(audio_datasets)}")
    
    batch_size = cfg.batch_size
    num_workers = cfg.num_workers
    pin_memory = cfg.pin_memory
    sampler, loader = construct_loader(dataset,
                                       batch_size,
                                       num_workers,
                                       shuffle=True,
                                       drop_last=False,
                                       pin_memory=pin_memory)

    return dataset, sampler, loader


def setup_test_datasets(cfg):
    """Setup test dataset from config."""
    test_dataset_info = cfg.data.get('test_dataset')
    
    if not test_dataset_info:
        raise ValueError("No test_dataset specified in config.data")
    
    dataset_path = test_dataset_info['path']
    split_name = test_dataset_info.get('split', 'test')
    
    log.info(f"Loading test dataset: {dataset_path}/{split_name}")
    
    # Load and expand dataset config
    dataset_cfg = load_dataset_config(dataset_path)
    expanded_splits = expand_dataset_config(dataset_cfg)
    
    if split_name not in expanded_splits:
        raise ValueError(f"Split {split_name} not found in {dataset_path}")
    
    split_cfg = expanded_splits[split_name]
    dataset = load_audio_data(cfg, split_cfg)

    batch_size = cfg.eval_batch_size
    num_workers = cfg.num_workers
    pin_memory = cfg.pin_memory
    sampler, loader = construct_loader(dataset,
                                       batch_size,
                                       num_workers,
                                       shuffle=False,
                                       drop_last=False,
                                       pin_memory=pin_memory)

    return dataset, sampler, loader


def setup_val_datasets(cfg: DictConfig) -> tuple[Dataset, DataLoader, DataLoader]:
    """Setup validation dataset from config."""
    val_dataset_info = cfg.data.get('validation_dataset')
    
    if not val_dataset_info:
        raise ValueError("No validation_dataset specified in config.data")
    
    dataset_path = val_dataset_info['path']
    split_name = val_dataset_info.get('split', 'val')
    
    log.info(f"Loading validation dataset: {dataset_path}/{split_name}")
    
    # Load and expand dataset config
    dataset_cfg = load_dataset_config(dataset_path)
    expanded_splits = expand_dataset_config(dataset_cfg)
    
    if split_name not in expanded_splits:
        raise ValueError(f"Split {split_name} not found in {dataset_path}")
    
    split_cfg = expanded_splits[split_name]
    dataset = load_audio_data(cfg, split_cfg)

    val_batch_size = cfg.batch_size
    val_eval_batch_size = cfg.eval_batch_size
    num_workers = cfg.num_workers
    pin_memory = cfg.pin_memory
    _, val_loader = construct_loader(dataset,
                                     val_batch_size,
                                     num_workers,
                                     shuffle=False,
                                     drop_last=False,
                                     pin_memory=pin_memory)
    _, eval_loader = construct_loader(dataset,
                                      val_eval_batch_size,
                                      num_workers,
                                      shuffle=False,
                                      drop_last=False,
                                      pin_memory=pin_memory)

    return dataset, val_loader, eval_loader


def error_avoidance_collate(batch):
    batch = list(filter(lambda x: x is not None, batch))   # batch = [x for x in batch if x is not None]
    return default_collate(batch)


def construct_loader(dataset: Dataset,
                     batch_size: int,
                     num_workers: int,
                     *,
                     shuffle: bool = True,
                     drop_last: bool = True,
                     pin_memory: bool = False,
                     error_avoidance: bool = False) -> tuple[DistributedSampler, DataLoader]:
    train_sampler = DistributedSampler(dataset, rank=local_rank, shuffle=shuffle)
    train_loader = DataLoader(dataset,
                              batch_size,
                              sampler=train_sampler,
                              num_workers=num_workers,
                              worker_init_fn=worker_init_fn,
                              drop_last=drop_last,
                              persistent_workers=num_workers > 0,
                              prefetch_factor=2,
                              pin_memory=pin_memory,
                              collate_fn=error_avoidance_collate if error_avoidance else None)
    return train_sampler, train_loader
