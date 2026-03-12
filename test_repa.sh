#!/bin/bash
# REPA Testing Script
# Runs two training experiments: one without REPA, one with REPA
# Compares training loss to ensure REPA integration works correctly

set -e

# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate ttm

# Set GPU and distributed training parameters
export CUDA_VISIBLE_DEVICES=0
NUM_GPUS=$(echo ${CUDA_VISIBLE_DEVICES:-""} | tr ',' '\n' | wc -l)
export OMP_NUM_THREADS=1

echo "=========================================="
echo "REPA Testing Script"
echo "=========================================="
echo "Using $NUM_GPUS GPU(s): $CUDA_VISIBLE_DEVICES"
echo ""
echo "NOTE: This test assumes you have prepared z_t embeddings"
echo "      in your dataset NPZ files. If not, REPA will be"
echo "      skipped even when enabled."
echo ""

# Test 1: Without REPA (baseline)
echo ">>> Test 1: Training WITHOUT REPA (baseline)"
echo ">>> Command: torchrun --standalone --nproc_per_node=$NUM_GPUS train.py --config-path config --config-name train_mini_repa_test model.enable_repa=false repa.enable=false exp_id=mini_repa_test_no_repa"
echo ""
torchrun --standalone --nproc_per_node=$NUM_GPUS train.py \
  --config-path config \
  --config-name train_mini_repa_test \
  model.enable_repa=false \
  repa.enable=false \
  exp_id=mini_repa_test_no_repa

echo ""
echo "=========================================="
echo ""

# Test 2: With REPA (default hyperparameters)
echo ">>> Test 2: Training WITH REPA (default hyperparameters)"
echo ">>> Parameters: lambda_repa=1.0, alpha=2.0, repa_weight=0.1"
echo ">>> Command: torchrun --standalone --nproc_per_node=$NUM_GPUS train.py --config-path config --config-name train_mini_repa_test model.enable_repa=true repa.enable=true exp_id=mini_repa_test_with_repa"
echo ""
torchrun --standalone --nproc_per_node=$NUM_GPUS train.py \
  --config-path config \
  --config-name train_mini_repa_test \
  model.enable_repa=true \
  repa.enable=true \
  exp_id=mini_repa_test_with_repa

echo ""
echo "=========================================="
echo ""

# Test 3: With REPA (aggressive weighting)
echo ">>> Test 3: Training WITH REPA (aggressive time weighting)"
echo ">>> Parameters: lambda_repa=2.0, alpha=4.0, repa_weight=0.2"
echo ">>> Command: torchrun --standalone --nproc_per_node=$NUM_GPUS train.py --config-path config --config-name train_mini_repa_test repa.lambda_repa=2.0 repa.alpha=4.0 repa.repa_weight=0.2 exp_id=mini_repa_test_aggressive"
echo ""
torchrun --standalone --nproc_per_node=$NUM_GPUS train.py \
  --config-path config \
  --config-name train_mini_repa_test \
  model.enable_repa=true \
  repa.enable=true \
  repa.lambda_repa=2.0 \
  repa.alpha=4.0 \
  repa.repa_weight=0.2 \
  exp_id=mini_repa_test_aggressive

echo ""
echo "=========================================="
echo "All tests completed!"
echo "=========================================="
echo ""
echo "Results saved to:"
echo "  - ./exps/mini_repa_test_no_repa/       (baseline)"
echo "  - ./exps/mini_repa_test_with_repa/     (default REPA)"
echo "  - ./exps/mini_repa_test_aggressive/    (aggressive REPA)"
echo ""
echo "Compare the training logs to verify REPA integration:"
echo "  1. All runs should complete without errors"
echo "  2. REPA runs should show 'Network: REPA enabled' in logs"
echo "  3. Check for repa_loss and repa_time_weight in TensorBoard"
echo "  4. Compare loss curves - REPA may improve convergence"
echo "  5. If z_t embeddings are missing, REPA will be skipped (check logs)"
echo ""
echo "View logs with:"
echo "  tensorboard --logdir=./exps/"
echo ""
