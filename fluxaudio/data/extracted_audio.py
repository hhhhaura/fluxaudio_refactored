import logging
from pathlib import Path
from typing import Union, Optional

import pandas as pd
import torch
from tensordict import TensorDict
from torch.utils.data.dataset import Dataset
from torch.utils.data import DataLoader

from fluxaudio.utils.dist_utils import local_rank
import numpy as np
import glob
import torch.nn.functional as F
log = logging.getLogger()


class ExtractedAudio(Dataset):  
    def __init__(
        self,
        tsv_path: Union[str, Path],
        *,
        concat_cond: bool, 
        npz_dir: Union[str, Path],
        data_dim: dict[str, int],
    ):
        super().__init__()
        self.data_dim = data_dim
        df = pd.read_csv(tsv_path, sep='\t')
        self.df_list = df.to_dict('records') # id, caption, norm_clap (optional)
        self.ids = [str(d['id']) for d in self.df_list]
        
        # Check if norm_clap column exists for Beta Distribution sampling
        self.has_norm_clap = 'norm_clap' in df.columns
        if self.has_norm_clap:
            log.info(f'norm_clap column found in TSV - Beta Distribution timestep sampling available')
        else:
            log.info(f'norm_clap column not found in TSV - using default timestep sampling')
        
        npz_files = glob.glob(f"{npz_dir}/*.npz")
        self.concat_cond = concat_cond
    
        if self.concat_cond: 
            log.info(f'We will concat the pooled seq_cond and glob_cond for conditioning')

        # dimension check - use first available NPZ file
        if not npz_files:
            raise ValueError(f"No NPZ files found in {npz_dir}")
        sample = np.load(npz_files[0])  
        mean_s = [len(npz_files)] + list(sample['mean'].shape)
        std_s = [len(npz_files)] + list(sample['std'].shape)
        seq_cond_s = [len(npz_files)] + list(sample['seq_cond'].shape)
        glob_cond_s = [len(npz_files)] + list(sample['glob_cond'].shape)
        if self.concat_cond: 
            glob_cond_s[-1] = glob_cond_s[-1] + seq_cond_s[-1]

        log.info(f'Loading {len(npz_files)} npz files from {npz_dir}')
        log.info(f'Loaded mean: {mean_s}.')
        log.info(f'Loaded std: {std_s}.')
        log.info(f'Loaded seq_cond: {seq_cond_s}.')
        log.info(f'Loaded glob_cond: {glob_cond_s}.') 

        #assert len(npz_files) == len(self.df_list), 'Number mismatch between npz files and tsv items'
        assert mean_s[1] == self.data_dim['latent_seq_len'], \
            f'{mean_s[1]} != {self.data_dim["latent_seq_len"]}'
        assert std_s[1] == self.data_dim['latent_seq_len'], \
            f'{std_s[1]} != {self.data_dim["latent_seq_len"]}'
        assert seq_cond_s[1] == self.data_dim['seq_cond_seq_len'], \
            f'{seq_cond_s[1]} != {self.data_dim["seq_cond_seq_len"]}'
        assert seq_cond_s[-1] == self.data_dim['seq_cond_dim'], \
            f'{seq_cond_s[-1]} != {self.data_dim["seq_cond_dim"]}'
        assert glob_cond_s[-1] == self.data_dim['glob_cond_dim'], \
            f'{glob_cond_s[-1]} != {self.data_dim["glob_cond_dim"]}'
    
        self.npz_dir = npz_dir
        
        # Check if z_t (REPA embeddings) are available in NPZ files
        if 'z_t' in sample:
            z_t_shape = sample['z_t'].shape
            log.info(f'REPA embeddings (z_t) found in NPZ files: {z_t_shape}')

    def compute_latent_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        # !TODO here we may consider load pre-computed latent mean & std
        raise NotImplementedError('Please manually compute latent stats outside. ')
    
    def __getitem__(self, idx):
        npz_path = f'{self.npz_dir}/{self.ids[idx]}.npz'
        np_data = np.load(npz_path)
        seq_cond = torch.from_numpy(np_data['seq_cond'])
        glob_cond = torch.from_numpy(np_data['glob_cond'])
        if self.concat_cond: 
            glob_cond = torch.cat([seq_cond.mean(dim=-2),
                                         glob_cond], dim=-1)   # [b, d+d_c]

        out_dict = {
            'id': str(self.df_list[idx]['id']),
            'a_mean': torch.from_numpy(np_data['mean']).float(), 
            'a_std': torch.from_numpy(np_data['std']).float(), 
            'seq_cond': seq_cond.float(), 
            'glob_cond': glob_cond.float(),
            'caption': self.df_list[idx]['caption'],
        }
        
        # Load REPA CLAP audio embedding (z_t) if available in NPZ
        if 'z_t' in np_data:
            out_dict['z_t'] = torch.from_numpy(np_data['z_t']).float()
        
        # Load normalized CLAP score if available for Beta Distribution timestep sampling
        if self.has_norm_clap and 'norm_clap' in self.df_list[idx]:
            norm_clap_val = self.df_list[idx]['norm_clap']
            # Handle potential NaN or missing values
            if pd.notna(norm_clap_val):
                out_dict['norm_clap'] = float(norm_clap_val)
            else:
                out_dict['norm_clap'] = 0.5  # Default to middle value if missing

        return out_dict

    def __len__(self):
        return len(self.ids)
    

if __name__ == '__main__': 

    from fluxaudio.utils.dist_utils import info_if_rank_zero, local_rank, world_size
    import torch.distributed as distributed
    from datetime import timedelta
    from torch.utils.data.distributed import DistributedSampler


    def distributed_setup():
        distributed.init_process_group(backend="nccl", timeout=timedelta(hours=2))
        log.info(f'Initialized: local_rank={local_rank}, world_size={world_size}')
        return local_rank, world_size

    distributed_setup()

    tsv_path = '/hpc_stor03/sjtu_home/xiquan.li/TTA/MMAudio/training/audiocaps/train-memmap-t5-clap.tsv'

    data_dim = {'latent_seq_len': 312, 
                'seq_cond_seq_len': 77,
                'seq_cond_dim': 1024, 
                'glob_cond_dim': 512}

    dataset = ExtractedAudio(tsv_path=tsv_path,
                                    npz_dir=npz_dir,
                                    data_dim=data_dim)
    loader = DataLoader(dataset,
                        16,
                        num_workers=8,
                        persistent_workers=8,
                        pin_memory=False)
    train_sampler = DistributedSampler(dataset, rank=local_rank, shuffle=True)


    for b in loader: 
        print(b['a_mean'].shape)
        break