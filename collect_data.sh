#!/bin/bash

# task_name=${1}
# task_config=${2}
# gpu_id=${3}

./script/.update_path.sh > /dev/null 2>&1

export CUDA_VISIBLE_DEVICES=0

PYTHONWARNINGS=ignore::UserWarning \
python script/collect_data.py click_bell RoboTwin_aloha
rm -rf data/click_bell/RoboTwin_aloha/.cache
