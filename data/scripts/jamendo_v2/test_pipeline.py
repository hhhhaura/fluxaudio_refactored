#!/usr/bin/env python3
"""
Small-scale test of the Jamendo v2 pipeline.
Tests with a tiny subset of data to verify everything works.
"""

import json
import logging
from pathlib import Path
import sys

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
log = logging.getLogger()

# Test configuration
TEST_OUTPUT_DIR = Path("/home/hhhhaura/dmir_lab/ICME26-ATTM/v2/data/scripts/jamendo_v2/test_output")
MF_JSON = Path("/home/hhhhaura/dmir_lab/datasets/jamendo/captions/jamendo_mf.json")
QWEN_JSON = Path("/home/hhhhaura/dmir_lab/datasets/jamendo/captions/jamendo_qwen.json")
AUDIO_ROOT = Path("/home/hhhhaura/dmir_lab/datasets/jamendo/separated_full")
CLAP_CHECKPOINT = Path("/home/hhhhaura/dmir_lab/ICME26-ATTM/v1/weights/music_speech_audioset_epoch_15_esc_89.98.pt")

NUM_TEST_AUDIO = 5  # Test with just 5 audio files


def create_test_caption_files():
    """Create small test caption files with just a few samples."""
    log.info("Creating test caption files...")
    
    # Load original caption files
    with open(MF_JSON, 'r') as f:
        mf_data = json.load(f)
    with open(QWEN_JSON, 'r') as f:
        qwen_data = json.load(f)
    
    # Find common paths and select first N that exist
    mf_dict = {item['path']: item['caption'] for item in mf_data}
    qwen_dict = {item['path']: item['caption'] for item in qwen_data}
    common_paths = set(mf_dict.keys()) & set(qwen_dict.keys())
    
    log.info(f"Total common paths: {len(common_paths)}")
    
    # Select test samples
    test_paths = []
    for path in sorted(common_paths):
        # Convert to instrumental path
        path_parts = path.rsplit('.', 1)
        instrumental_path = f"{path_parts[0]}_instrumental.mp3"
        audio_path = AUDIO_ROOT / instrumental_path
        
        if audio_path.exists():
            test_paths.append(path)
            if len(test_paths) >= NUM_TEST_AUDIO:
                break
    
    log.info(f"Selected {len(test_paths)} test audio files")
    
    # Create test caption files
    test_mf_data = [{'path': p, 'caption': mf_dict[p]} for p in test_paths]
    test_qwen_data = [{'path': p, 'caption': qwen_dict[p]} for p in test_paths]
    
    TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    test_mf_json = TEST_OUTPUT_DIR / 'test_jamendo_mf.json'
    test_qwen_json = TEST_OUTPUT_DIR / 'test_jamendo_qwen.json'
    
    with open(test_mf_json, 'w') as f:
        json.dump(test_mf_data, f, indent=2)
    with open(test_qwen_json, 'w') as f:
        json.dump(test_qwen_data, f, indent=2)
    
    log.info(f"Created test caption files:")
    log.info(f"  MF: {test_mf_json}")
    log.info(f"  Qwen: {test_qwen_json}")
    
    return test_mf_json, test_qwen_json


def test_tsv_preparation(test_mf_json, test_qwen_json):
    """Test TSV preparation with small dataset."""
    log.info("\n" + "="*60)
    log.info("Testing TSV Preparation...")
    log.info("="*60)
    
    from prepare_jamendo_tsv_v2 import prepare_jamendo_tsv_v2
    
    try:
        train_df, val_df, test_df = prepare_jamendo_tsv_v2(
            mf_json_path=str(test_mf_json),
            qwen_json_path=str(test_qwen_json),
            audio_root=str(AUDIO_ROOT),
            output_dir=str(TEST_OUTPUT_DIR / 'data'),
            clap_checkpoint=str(CLAP_CHECKPOINT),
            train_ratio=0.6,
            val_ratio=0.2,
            test_ratio=0.2,
            random_seed=42,
            num_segments_per_audio=5,  # Reduced from 20 for testing
            top_k_segments=2,  # Reduced from 3 for testing
            clap_threshold_high=0.33,
            clap_threshold_low=0.2,
            segment_duration=10.0,
            max_val_samples=2,
            max_test_samples=2
        )
        
        log.info("\n✓ TSV preparation completed successfully!")
        log.info(f"  Train samples: {len(train_df)}")
        log.info(f"  Val samples: {len(val_df)}")
        log.info(f"  Test samples: {len(test_df)}")
        
        if len(train_df) > 0:
            log.info(f"\n  Train bucket distribution:")
            log.info(f"    Bucket 1: {len(train_df[train_df['bucket']==1])}")
            log.info(f"    Bucket 0: {len(train_df[train_df['bucket']==0])}")
        
        return True
        
    except Exception as e:
        log.error(f"\n✗ TSV preparation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_feature_extraction():
    """Test feature extraction with prepared TSV files."""
    log.info("\n" + "="*60)
    log.info("Testing Feature Extraction...")
    log.info("="*60)
    
    import torch
    from extract_jamendo_features_v2 import extract_features_for_split
    from fluxaudio.model.utils.features_utils import FeaturesUtils
    
    try:
        data_dir = TEST_OUTPUT_DIR / 'data'
        
        # Use absolute paths for weights and config
        project_root = Path('/home/hhhhaura/dmir_lab/ICME26-ATTM/v2')
        vae_ckpt = project_root / 'weights/v1-16.pth'
        vocoder_ckpt = project_root / 'weights/best_netG.pt'
        encoder_config = project_root / 'config/encoders/encoders.yaml'
        
        # Initialize FeaturesUtils
        log.info("Initializing FeaturesUtils...")
        feature_utils = FeaturesUtils(
            tod_vae_ckpt=str(vae_ckpt),
            bigvgan_vocoder_ckpt=str(vocoder_ckpt),
            enable_conditions=True,
            encoder_name='t5_clap',
            mode='16k',
            need_vae_encoder=True,
            encoder_config_path=str(encoder_config)
        )
        
        if torch.cuda.is_available():
            feature_utils = feature_utils.cuda()
            device = 'cuda'
        else:
            device = 'cpu'
        
        feature_utils.eval()
        
        # Test on train split only
        tsv_path = data_dir / 'train-memmap.tsv'
        output_npz_dir = data_dir / 'train-npz-t5-clap'
        
        if not tsv_path.exists():
            log.error(f"TSV file not found: {tsv_path}")
            return False
        
        extract_features_for_split(
            tsv_path=tsv_path,
            audio_root=AUDIO_ROOT,
            output_npz_dir=output_npz_dir,
            feature_utils=feature_utils,
            device=device,
            target_duration=10.0,
            random_seed=42,
            use_opt_prompt=True
        )
        
        # Check outputs
        npz_files = list(output_npz_dir.glob('*.npz'))
        log.info(f"\n✓ Feature extraction completed successfully!")
        log.info(f"  NPZ files created: {len(npz_files)}")
        
        if len(npz_files) > 0:
            # Verify NPZ content
            import numpy as np
            sample_npz = np.load(npz_files[0])
            log.info(f"\n  Sample NPZ file: {npz_files[0].name}")
            log.info(f"    Keys: {list(sample_npz.keys())}")
            log.info(f"    mean shape: {sample_npz['mean'].shape}")
            log.info(f"    std shape: {sample_npz['std'].shape}")
            log.info(f"    seq_cond shape: {sample_npz['seq_cond'].shape}")
            log.info(f"    glob_cond shape: {sample_npz['glob_cond'].shape}")
        
        return True
        
    except Exception as e:
        log.error(f"\n✗ Feature extraction failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_outputs():
    """Verify all outputs are correct."""
    log.info("\n" + "="*60)
    log.info("Verifying Outputs...")
    log.info("="*60)
    
    data_dir = TEST_OUTPUT_DIR / 'data'
    
    # Check TSV files
    tsv_files = {
        'train-memmap.tsv': ['id', 'caption', 'opt_prompt', 'bucket'],
        'val-memmap.tsv': ['id', 'caption', 'opt_prompt'],
        'test-memmap.tsv': ['id', 'caption', 'opt_prompt']
    }
    
    import pandas as pd
    
    all_good = True
    
    for tsv_file, expected_cols in tsv_files.items():
        tsv_path = data_dir / tsv_file
        if tsv_path.exists():
            df = pd.read_csv(tsv_path, sep='\t')
            if list(df.columns) == expected_cols:
                log.info(f"✓ {tsv_file}: {len(df)} rows, columns OK")
            else:
                log.error(f"✗ {tsv_file}: Wrong columns. Expected {expected_cols}, got {list(df.columns)}")
                all_good = False
        else:
            log.warning(f"⚠ {tsv_file}: Not found")
    
    # Check NPZ files
    npz_dir = data_dir / 'train-npz-t5-clap'
    if npz_dir.exists():
        npz_files = list(npz_dir.glob('*.npz'))
        log.info(f"✓ NPZ files: {len(npz_files)} created")
    else:
        log.warning(f"⚠ NPZ directory not found")
    
    return all_good


def main():
    log.info("="*60)
    log.info("Jamendo v2 Pipeline Test")
    log.info("="*60)
    log.info(f"Test output directory: {TEST_OUTPUT_DIR}")
    log.info(f"Testing with {NUM_TEST_AUDIO} audio files")
    log.info("")
    
    # Step 1: Create test caption files
    test_mf_json, test_qwen_json = create_test_caption_files()
    
    # Step 2: Test TSV preparation
    tsv_success = test_tsv_preparation(test_mf_json, test_qwen_json)
    if not tsv_success:
        log.error("\n❌ Test failed at TSV preparation stage")
        sys.exit(1)
    
    # Step 3: Test feature extraction
    feature_success = test_feature_extraction()
    if not feature_success:
        log.error("\n❌ Test failed at feature extraction stage")
        sys.exit(1)
    
    # Step 4: Verify outputs
    verify_success = verify_outputs()
    
    # Final summary
    log.info("\n" + "="*60)
    if tsv_success and feature_success and verify_success:
        log.info("✅ ALL TESTS PASSED!")
        log.info("="*60)
        log.info("\nThe pipeline is working correctly.")
        log.info("You can now run the full pipeline with:")
        log.info("  ./run_pipeline.sh")
    else:
        log.info("⚠️  SOME TESTS HAD ISSUES")
        log.info("="*60)
        log.info("\nPlease review the errors above.")
    
    log.info(f"\nTest outputs saved to: {TEST_OUTPUT_DIR}")


if __name__ == '__main__':
    main()
