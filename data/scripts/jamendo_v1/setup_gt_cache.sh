#!/bin/bash
# Setup ground truth cache for Jamendo V1 test set evaluation
# This script extracts reference audio clips for FAD metric computation

set -e

echo "Setting up ground truth cache for Jamendo V1 test set..."

cd /home/hhhhaura/dmir_lab/ICME26-ATTM/v1

python data/scripts/jamendo_v1/setup_test_reference_audio.py \
    --test_tsv data/jamendo_v1/test-memmap.tsv \
    --test_full_tsv data/jamendo_v1/test-full.tsv \
    --audio_root /home/hhhhaura/dmir_lab/datasets/jamendo/separated_full \
    --cache_dir data/jamendo_v1_t5clap/test-features \
    --duration 10.0 \
    --sample_rate 16000

echo "Done! Reference audio cache is ready for evaluation."
