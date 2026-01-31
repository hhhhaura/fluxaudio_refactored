export CUDA_VISIBLE_DEVICES=0

num_steps=25
ckpt_path=./weights/fluxaudio_s_full.pth
output_path=./exps/fluxaudio_s_full/test_${num_steps}nfe_fp32

python eval.py \
    --variant "fluxaudio_s" \
    --model_path "$ckpt_path" \
    --output $output_path/audio \
    --cfg_strength 4.5 \
    --num_steps $num_steps \
    --encoder_name t5_clap \
    --duration 10 \
    --use_rope \
    --text_c_dim 512 \
    --test_set audiocaps_test
