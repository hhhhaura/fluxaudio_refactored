import logging
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torchdiffeq import odeint

log = logging.getLogger()


## partially from https://github.com/gle-bellier/flow-matching
class FlowMatching:

    def __init__(self, min_sigma: float = 0.0, 
                 inference_mode='euler', 
                 num_steps: int = 25, 
                 reverse_flow: bool = True):
        # inference_mode: 'euler' or 'adaptive'
        # num_steps: number of steps in the euler inference mode
        # !TODO activate min_sigma 
        super().__init__()
        self.min_sigma = min_sigma
        self.inference_mode = inference_mode
        self.num_steps = num_steps
        self.reverse_flow = reverse_flow

        assert self.inference_mode in ['euler', 'adaptive']
        if self.inference_mode == 'adaptive' and num_steps > 0:
            log.info('The number of steps is ignored in adaptive inference mode ')

    def get_conditional_flow(self, x0: torch.Tensor, x1: torch.Tensor,
                             t: torch.Tensor) -> torch.Tensor:
        # which is psi_t(x), eq 22 in flow matching for generative models
        t = t[:, None, None].expand_as(x0)
        if self.reverse_flow:
            return (1 - t) * x1 + t * x0  # xt = (1-t)*x1 + t*x0 -> vt = x0 - x1
        else:
            return (1 - t) * x0 + t * x1  # xt = (1-t)*x0 + t*x1 -> vt = x1 - x0

    def loss(self, predicted_v: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        # return the mean error without reducing the batch dimension
        reduce_dim = list(range(1, len(predicted_v.shape)))
        if self.reverse_flow:
            target_v = x0 - x1  
        else:
            target_v = x1 - x0 
        return (predicted_v - target_v).pow(2).mean(dim=reduce_dim)
    def repa_loss(self, z_s: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        """Compute REPA cosine similarity loss.
        
        L_REPA = 1 - (z_s · z_t) / (||z_s|| ||z_t||)
        
        Args:
            z_s: [B, D] predicted reward embeddings from model
            z_t: [B, D] target reward embeddings from dataset
        Returns:
            loss: [B] per-sample REPA loss (not reduced over batch)
        """
        # Normalize embeddings
        z_s_norm = F.normalize(z_s, p=2, dim=-1)
        z_t_norm = F.normalize(z_t, p=2, dim=-1)
        
        # Cosine similarity
        cos_sim = (z_s_norm * z_t_norm).sum(dim=-1)  # [B]
        
        # REPA loss: 1 - cosine_similarity
        loss = 1.0 - cos_sim
        return loss
    
    def repa_time_weight(self, t: torch.Tensor, lambda_repa: float = 1.0, alpha: float = 2.0) -> torch.Tensor:
        """Compute time-dependent weighting for REPA.
        
        w(t) = λ * (1 - t)^α
        
        Args:
            t: [B] timesteps in [0, 1]
            lambda_repa: scaling factor λ
            alpha: power factor α (higher = more weight on early timesteps)
        Returns:
            weights: [B] per-sample time-dependent weights
        """
        return lambda_repa * torch.pow(1.0 - t, alpha)
    def compute_repa_weighted_loss(self, 
                                    flow_loss: torch.Tensor,
                                    z_s: torch.Tensor, 
                                    z_t: torch.Tensor,
                                    t: torch.Tensor,
                                    lambda_repa: float = 1.0,
                                    alpha: float = 2.0,
                                    repa_weight: float = 0.1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Combine flow matching loss with REPA-weighted loss.
        
        Total loss = flow_loss + repa_weight * w(t) * L_REPA
        
        Args:
            flow_loss: [B] flow matching loss per sample
            z_s: [B, D] predicted reward embeddings
            z_t: [B, D] target reward embeddings
            t: [B] timesteps
            lambda_repa: λ parameter for time weighting
            alpha: α parameter for time weighting
            repa_weight: weight for REPA loss term
        Returns:
            total_loss: [B] combined loss per sample
            repa_loss: [B] REPA loss per sample (for logging)
            time_weights: [B] time-dependent weights (for logging)
        """
        # Compute REPA loss
        repa_loss = self.repa_loss(z_s, z_t)  # [B]
        
        # Compute time-dependent weights
        time_weights = self.repa_time_weight(t, lambda_repa, alpha)  # [B]
        
        # Weighted REPA loss
        weighted_repa_loss = repa_weight * time_weights * repa_loss
        
        # Total loss
        total_loss = flow_loss + weighted_repa_loss
        
        return total_loss, repa_loss, time_weights
    
    def get_x0_xt_c(
        self,
        x1: torch.Tensor,
        t: torch.Tensor,
        Cs: list[torch.Tensor],
        generator: Optional[torch.Generator] = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x0 = torch.empty_like(x1).normal_(generator=generator)

        xt = self.get_conditional_flow(x0, x1, t)
        return x0, x1, xt, Cs

    def to_prior(self, fn: Callable, x1: torch.Tensor) -> torch.Tensor:
        if self.reverse_flow:
            return self.run_t0_to_t1(fn, x1, 0, 1)
        else: 
            return self.run_t0_to_t1(fn, x1, 1, 0)

    def to_data(self, fn: Callable, x0: torch.Tensor) -> torch.Tensor:
        if self.reverse_flow:
            return self.run_t0_to_t1(fn, x0, 1, 0)
        else:
            return self.run_t0_to_t1(fn, x0, 0, 1)

    def run_t0_to_t1(self, fn: Callable, x0: torch.Tensor, t0: float, t1: float) -> torch.Tensor:
        # fn: a function that takes (t, x) and returns the direction x0->x1

        if self.inference_mode == 'adaptive':
            return odeint(fn, x0, torch.tensor([t0, t1], device=x0.device, dtype=x0.dtype))
        elif self.inference_mode == 'euler':
            x = x0
            steps = torch.linspace(t0, t1 - self.min_sigma, self.num_steps + 1)
            for ti, t in enumerate(steps[:-1]):
                flow = fn(t, x)
                next_t = steps[ti + 1]
                dt = next_t - t
                x = x + dt * flow

        return x
