#!/bin/bash
# Generate parallel feature extraction commands for N processes
# Usage: bash generate_extract_commands.sh [num_processes] [gpu_ids]
# Example: bash generate_extract_commands.sh 4 "0,1,2,3"

# Configuration
PROJECT_ROOT="/home/hhhhaura/dmir_lab/ICME26-ATTM/v2"
DATA_DIR="/home/hhhhaura/dmir_lab/ICME26-ATTM/v2/data/jamendo_v2"
AUDIO_ROOT="/home/hhhhaura/dmir_lab/datasets/jamendo/separated_full"
VAE_CKPT="$PROJECT_ROOT/weights/v1-16.pth"
VOCODER_CKPT="$PROJECT_ROOT/weights/best_netG.pt"
ENCODER_CONFIG="$PROJECT_ROOT/config/encoders/encoders.yaml"

# Parse arguments
NUM_PROCESSES=${1:-6}
GPU_IDS=${2:-"0,0,0,1,2,3"}

# Convert GPU_IDS to array
IFS=',' read -ra GPUS <<< "$GPU_IDS"
NUM_GPUS=${#GPUS[@]}

cat << 'EOF'
#!/bin/bash
# Auto-generated feature extraction commands
EOF
echo "# Generated for ${NUM_PROCESSES} processes on GPUs: ${GPU_IDS}"
cat << EOF

set -e

# Configuration
PROJECT_ROOT="${PROJECT_ROOT}"
DATA_DIR="${DATA_DIR}"
AUDIO_ROOT="${AUDIO_ROOT}"
VAE_CKPT="${VAE_CKPT}"
VOCODER_CKPT="${VOCODER_CKPT}"
ENCODER_CONFIG="${ENCODER_CONFIG}"
TOTAL_PROCESSES=${NUM_PROCESSES}
EOF
cat << 'EOF'

# Activate conda environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ttm

cd $PROJECT_ROOT/data/scripts/jamendo_v2

EOF
echo "echo \"=========================================\""
echo "echo \"Feature Extraction (${NUM_PROCESSES} processes)\""
echo "echo \"Run each command in a separate terminal\""
echo "echo \"=========================================\""
echo "echo \"\""

# Generate commands for each process
for ((i=0; i<NUM_PROCESSES; i++)); do
    # Assign GPU in round-robin fashion
    GPU_ID=${GPUS[$((i % NUM_GPUS))]}
    
    echo "echo \"# Terminal $((i+1)): Process ${i} on GPU ${GPU_ID}\""
    cat << EOF
CUDA_VISIBLE_DEVICES=${GPU_ID} python3 extract_jamendo_features_v2.py \\
    --data_dir "${DATA_DIR}" \\
    --audio_root "${AUDIO_ROOT}" \\
    --vae_ckpt "${VAE_CKPT}" \\
    --vocoder_ckpt "${VOCODER_CKPT}" \\
    --encoder_config "${ENCODER_CONFIG}" \\
    --splits train \\
    --device cuda \\
    --duration 10.0 \\
    --random_seed 42 \\
    --use_caption \\
    --process_id ${i} \\
    --num_processes ${NUM_PROCESSES}

EOF
    echo "echo \"\""
done
