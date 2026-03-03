export CUDA_VISIBLE_DEVICES=0

# All configuration is now in the YAML file
# No command-line overrides are allowed
# Edit config/eval_fluxaudio_s_t5clap.yaml to change parameters

python eval.py \
    --config-path config \
    --config-name eval_fluxaudio_s_t5clap.yaml
