train_config_name=$1
model_name=$2
gpu_use=$3

export CUDA_VISIBLE_DEVICES=$gpu_use
echo $CUDA_VISIBLE_DEVICES
if [ -f .venv/bin/activate ]; then
	# Activate project virtualenv so the correct python/jax are used.
	. .venv/bin/activate
fi

# Run training (ensure using venv's uv / python)
XLA_PYTHON_CLIENT_MEM_FRACTION=0.7 uv run scripts/train.py $train_config_name --exp-name=$model_name --overwrite