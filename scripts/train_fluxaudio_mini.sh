export CUDA_VISIBLE_DEVICES=0
NUM_GPUS=$(echo ${CUDA_VISIBLE_DEVICES:-""} | tr ',' '\n' | wc -l)

# Explicitly specify which config to use
MODEL_NAME=fluxaudio_s_rope
ENCODER_NAME=t5clap
DATA_NAME=mini
CONFIG_NAME=train_mini_rope.yaml

# Override specific parameters as needed
btz=4
num_iterations=1_000_000
version=1
exp_id=FluxAudio_${btz}_numgpus${NUM_GPUS}_iter${version}_${MODEL_NAME}_${ENCODER_NAME}_${DATA_NAME}
eval_btz=1
OMP_NUM_THREADS=1 \
CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES \
torchrun --standalone --nproc_per_node=$NUM_GPUS \
    train.py \
    --config-path config \
    --config-name ${CONFIG_NAME} \
    exp_id=$exp_id \
    batch_size=${btz} \
    eval_batch_size=${eval_btz} \
    num_iterations=$num_iterations \
    use_wandb=True
