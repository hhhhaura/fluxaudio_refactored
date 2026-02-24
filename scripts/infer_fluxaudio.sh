export CUDA_VISIBLE_DEVICES=0

# All configuration is now in the YAML file
# No command-line overrides are allowed
python infer.py \
    --config-path config \
    --config-name infer_fluxaudio_s_t5clap.yaml
