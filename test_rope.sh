#!/bin/bash
# RoPE Testing Script
# Runs two training experiments: one without RoPE, one with RoPE
# Compares training loss to ensure RoPE doesn't break training

set -e

# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate ttm

# Set GPU and distributed training parameters
export CUDA_VISIBLE_DEVICES=0
NUM_GPUS=$(echo ${CUDA_VISIBLE_DEVICES:-""} | tr ',' '\n' | wc -l)
export OMP_NUM_THREADS=1

echo "=========================================="
echo "RoPE Testing Script"
echo "=========================================="
echo "Using $NUM_GPUS GPU(s): $CUDA_VISIBLE_DEVICES"
echo ""

# Test 1: Without RoPE (baseline)
echo ">>> Test 1: Training WITHOUT RoPE (baseline)"
echo ">>> Command: torchrun --standalone --nproc_per_node=$NUM_GPUS train.py --config-path config --config-name train_mini_rope_test model.use_rope=false exp_id=mini_rope_test_no_rope"
echo ""
torchrun --standalone --nproc_per_node=$NUM_GPUS train.py \
    --config-path config \
    --config-name train_mini_rope_test \
    model.enable_repa=true \
    repa.enable=true \
    model.use_rope=false \
    exp_id=mini_rope_test_no_rope

echo ""
echo "=========================================="
echo ""

# Test 2: With RoPE
echo ">>> Test 2: Training WITH RoPE"
echo ">>> Command: torchrun --standalone --nproc_per_node=$NUM_GPUS train.py --config-path config --config-name train_mini_rope_test model.use_rope=true exp_id=mini_rope_test_with_rope"
echo ""
torchrun --standalone --nproc_per_node=$NUM_GPUS train.py \
    --config-path config \
    --config-name train_mini_rope_test \
    model.enable_repa=true \
    repa.enable=true \
    model.use_rope=true \
    exp_id=mini_rope_test_with_rope

echo ""
echo "=========================================="
echo "Both tests completed!"
echo "=========================================="
echo ""
echo "Results saved to:"
echo "  - ./exps/mini_rope_test_no_rope/"
echo "  - ./exps/mini_rope_test_with_rope/"
echo ""
echo "Compare the training logs to verify RoPE doesn't degrade training."
echo "Look for:"
echo "  1. Both runs should complete without errors"
echo "  2. Loss curves should be similar (RoPE may converge slightly faster)"
echo "  3. Check logs for 'Network: Enabling RoPE embeddings' in the RoPE run"
