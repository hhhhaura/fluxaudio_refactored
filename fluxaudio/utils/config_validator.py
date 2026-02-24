"""
Configuration validation utilities for FluxAudio.

Validates that encoder configurations match model requirements and are internally consistent.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
import yaml

log = logging.getLogger(__name__)


class ConfigValidationError(Exception):
    """Raised when configuration validation fails."""
    pass


class EncoderConfigValidator:
    """Validates encoder configuration for consistency and completeness."""
    
    REQUIRED_FIELDS = {
        'seq_model': str,
        'seq_cond_seq_len': int,
        'seq_cond_dim': int,
    }
    
    OPTIONAL_FIELDS = {
        'seq_checkpoint': (str, type(None)),
        'glob_model': (str, type(None)),
        'glob_checkpoint': (str, type(None)),
        'glob_cond_dim': (int, type(None)),
        'glob_enable_fusion': (bool, type(None)),
        'empty_string_paths': dict,
        'tokenizer': str,
    }
    
    def __init__(self, strict: bool = True):
        """
        Initialize validator.
        
        Args:
            strict: If True, raise errors on validation failures. If False, only log warnings.
        """
        self.strict = strict
        self.errors = []
        self.warnings = []
    
    def validate_encoder_config(self, encoder_name: str, encoder_config: Dict[str, Any]) -> bool:
        """
        Validate a single encoder configuration.
        
        Args:
            encoder_name: Name of the encoder
            encoder_config: Encoder configuration dictionary
        
        Returns:
            True if validation passes, False otherwise
        
        Raises:
            ConfigValidationError: If strict=True and validation fails
        """
        self.errors = []
        self.warnings = []
        
        # Check required fields
        for field, expected_type in self.REQUIRED_FIELDS.items():
            if field not in encoder_config:
                self.errors.append(f"{encoder_name}: Missing required field '{field}'")
            elif not isinstance(encoder_config[field], expected_type):
                self.errors.append(
                    f"{encoder_name}: Field '{field}' should be {expected_type.__name__}, "
                    f"got {type(encoder_config[field]).__name__}"
                )
        
        # Check optional fields have correct types
        for field, expected_types in self.OPTIONAL_FIELDS.items():
            if field in encoder_config:
                if not isinstance(expected_types, tuple):
                    expected_types = (expected_types,)
                if not isinstance(encoder_config[field], expected_types):
                    type_names = ' or '.join(t.__name__ for t in expected_types)
                    self.errors.append(
                        f"{encoder_name}: Field '{field}' should be {type_names}, "
                        f"got {type(encoder_config[field]).__name__}"
                    )
        
        # Validate glob_cond consistency
        has_glob_model = encoder_config.get('glob_model') is not None
        has_glob_cond_dim = encoder_config.get('glob_cond_dim') is not None
        
        if has_glob_model and not has_glob_cond_dim:
            self.errors.append(
                f"{encoder_name}: Has 'glob_model' but missing 'glob_cond_dim'"
            )
        elif has_glob_cond_dim and not has_glob_model:
            self.errors.append(
                f"{encoder_name}: Has 'glob_cond_dim' but missing 'glob_model'"
            )
        
        # Validate checkpoint paths exist if provided
        for checkpoint_field in ['seq_checkpoint', 'glob_checkpoint']:
            checkpoint_path = encoder_config.get(checkpoint_field)
            if checkpoint_path is not None and isinstance(checkpoint_path, str):
                if not checkpoint_path.startswith('hf-hub:') and not Path(checkpoint_path).exists():
                    self.warnings.append(
                        f"{encoder_name}: Checkpoint file not found: {checkpoint_path}"
                    )
        
        # Validate empty string paths
        if 'empty_string_paths' in encoder_config:
            empty_paths = encoder_config['empty_string_paths']
            if not isinstance(empty_paths, dict):
                self.errors.append(
                    f"{encoder_name}: 'empty_string_paths' should be a dict"
                )
            else:
                if 'seq_cond' not in empty_paths:
                    self.errors.append(
                        f"{encoder_name}: 'empty_string_paths' missing 'seq_cond'"
                    )
                
                # Check glob_cond path if glob_model exists
                if has_glob_model and 'glob_cond' not in empty_paths:
                    self.errors.append(
                        f"{encoder_name}: 'empty_string_paths' missing 'glob_cond' "
                        f"(required when glob_model is specified)"
                    )
        
        # Validate dimensions are positive
        for dim_field in ['seq_cond_dim', 'seq_cond_seq_len', 'glob_cond_dim']:
            if dim_field in encoder_config and encoder_config[dim_field] is not None:
                if encoder_config[dim_field] <= 0:
                    self.errors.append(
                        f"{encoder_name}: '{dim_field}' must be positive, got {encoder_config[dim_field]}"
                    )
        
        # Report results
        if self.errors:
            error_msg = f"Validation failed for encoder '{encoder_name}':\n" + "\n".join(f"  - {e}" for e in self.errors)
            if self.strict:
                raise ConfigValidationError(error_msg)
            else:
                log.error(error_msg)
        
        if self.warnings:
            warning_msg = f"Warnings for encoder '{encoder_name}':\n" + "\n".join(f"  - {w}" for w in self.warnings)
            log.warning(warning_msg)
        
        return len(self.errors) == 0
    
    def validate_all_encoders(self, encoder_configs: Dict[str, Dict[str, Any]]) -> bool:
        """
        Validate all encoder configurations.
        
        Args:
            encoder_configs: Dictionary of encoder configurations
        
        Returns:
            True if all validations pass, False otherwise
        """
        all_valid = True
        for encoder_name, encoder_config in encoder_configs.items():
            valid = self.validate_encoder_config(encoder_name, encoder_config)
            all_valid = all_valid and valid
        
        return all_valid


def validate_encoder_file(config_path: str, strict: bool = True) -> bool:
    """
    Validate an encoder configuration file.
    
    Args:
        config_path: Path to encoder config YAML file
        strict: If True, raise errors on validation failures
    
    Returns:
        True if validation passes, False otherwise
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Find encoder sets
    encoder_dict_key = 'cond_encoder_sets' if 'cond_encoder_sets' in config else 'encoders'
    
    if encoder_dict_key not in config:
        raise ConfigValidationError(
            f"Config file must contain '{encoder_dict_key}' section"
        )
    
    validator = EncoderConfigValidator(strict=strict)
    return validator.validate_all_encoders(config[encoder_dict_key])


def validate_model_encoder_compatibility(
    model_config: Dict[str, Any],
    encoder_config: Dict[str, Any],
    data_dim_config: Dict[str, Any]
) -> List[str]:
    """
    Validate that model, encoder, and data_dim configurations are compatible.
    
    Args:
        model_config: Model configuration
        encoder_config: Encoder configuration
        data_dim_config: Data dimension configuration
    
    Returns:
        List of compatibility issues (empty if compatible)
    """
    issues = []
    
    # Check that conditioning dimensions match
    if 'seq_cond_dim' in encoder_config and 'seq_cond_dim' in data_dim_config:
        if encoder_config['seq_cond_dim'] != data_dim_config['seq_cond_dim']:
            issues.append(
                f"seq_cond_dim mismatch: encoder={encoder_config['seq_cond_dim']}, "
                f"data_dim={data_dim_config['seq_cond_dim']}"
            )
    
    if 'seq_cond_seq_len' in encoder_config and 'seq_cond_seq_len' in data_dim_config:
        if encoder_config['seq_cond_seq_len'] != data_dim_config['seq_cond_seq_len']:
            issues.append(
                f"seq_cond_seq_len mismatch: encoder={encoder_config['seq_cond_seq_len']}, "
                f"data_dim={data_dim_config['seq_cond_seq_len']}"
            )
    
    if 'glob_cond_dim' in encoder_config and 'glob_cond_dim' in data_dim_config:
        if encoder_config['glob_cond_dim'] != data_dim_config['glob_cond_dim']:
            issues.append(
                f"glob_cond_dim mismatch: encoder={encoder_config['glob_cond_dim']}, "
                f"data_dim={data_dim_config['glob_cond_dim']}"
            )
    
    # Check that latent dimensions are consistent
    if 'latent_dim' in model_config and 'latent_dim' in data_dim_config:
        if model_config['latent_dim'] != data_dim_config['latent_dim']:
            issues.append(
                f"latent_dim mismatch: model={model_config['latent_dim']}, "
                f"data_dim={data_dim_config['latent_dim']}"
            )
    
    if 'latent_seq_len' in model_config and 'latent_seq_len' in data_dim_config:
        if model_config['latent_seq_len'] != data_dim_config['latent_seq_len']:
            issues.append(
                f"latent_seq_len mismatch: model={model_config['latent_seq_len']}, "
                f"data_dim={data_dim_config['latent_seq_len']}"
            )
    
    return issues


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python -m fluxaudio.utils.config_validator <encoder_config.yaml>")
        sys.exit(1)
    
    config_path = sys.argv[1]
    
    logging.basicConfig(level=logging.INFO)
    
    try:
        valid = validate_encoder_file(config_path, strict=False)
        if valid:
            print(f"\n✓ All encoder configurations are valid!")
            sys.exit(0)
        else:
            print(f"\n✗ Some encoder configurations have issues (see warnings above)")
            sys.exit(1)
    except Exception as e:
        print(f"\n✗ Validation failed: {e}")
        sys.exit(1)
