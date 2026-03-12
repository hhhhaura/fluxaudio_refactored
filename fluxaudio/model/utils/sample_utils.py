from typing import Optional

import torch


def log_normal_sample(x: torch.Tensor,
                      generator: Optional[torch.Generator] = None,
                      m: float = 0.0,
                      s: float = 1.0) -> torch.Tensor:
    bs = x.shape[0]
    s = torch.randn(bs, device=x.device, generator=generator) * s + m
    return torch.sigmoid(s)


def beta_distribution_sample(
    clap_scores: torch.Tensor,
    generator: Optional[torch.Generator] = None,
    lambda_beta: float = 5.0
) -> torch.Tensor:
    # TODO: verify this logic!!!
    """
        Sample timesteps from Beta Distribution based on CLAP scores.
        
        P(t | S) = Beta(t; α(S), β(S))
        
        Logic:
        - S → 1 (High quality): α → 1.0. Beta(1,1) is Uniform. Model learns full path.
        - S → 0 (Low quality): α → 1+λ. Mass shifts toward t=1. 
        This "hides" low-quality data in high noise levels to capture global structure 
        without overfitting to artifacts.
    """
    # Ensure float32 for numerical stability (distributions don't work well with bfloat16)
    clap_scores = clap_scores.float()
    
    # Compute alpha parameter: α(S) = 1 + λ(1 - S)
    alpha = 1.0 + lambda_beta * (1.0 - clap_scores)
    
    # Beta parameter is constant: β(S) = 1
    beta = torch.ones_like(alpha)
    
    # Sample from Beta distribution using Gamma distributions
    # Beta(α, β) = Gamma(α, 1) / (Gamma(α, 1) + Gamma(β, 1))
    gamma_alpha_dist = torch.distributions.Gamma(alpha, torch.ones_like(alpha))
    gamma_beta_dist = torch.distributions.Gamma(beta, torch.ones_like(beta))
    
    # Sample from Gamma distributions
    # Note: PyTorch distributions don't support generator parameter directly
    # We use rsample() which supports gradients but samples are still random
    if generator is not None:
        # Set manual seed for reproducibility
        # This is a workaround since distributions don't accept generator
        current_state = torch.get_rng_state()
        torch.manual_seed(generator.initial_seed())
        
        x = gamma_alpha_dist.sample()
        y = gamma_beta_dist.sample()
        
        # Restore RNG state
        torch.set_rng_state(current_state)
    else:
        x = gamma_alpha_dist.sample()
        y = gamma_beta_dist.sample()
    
    # Beta sample: t = x / (x + y)
    t = x / (x + y)
    
    return t