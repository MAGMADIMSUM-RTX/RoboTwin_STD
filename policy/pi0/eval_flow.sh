#!/bin/bash
# Model path: checkpoints/{train_config_name}/{model_name}/{checkpoint_id}/

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.4

C_RED='\033[0;31m'
C_GREEN='\033[0;32m'
C_YELLOW='\033[0;33m'
C_BLUE='\033[0;34m'
C_RESET='\033[0m'

TASKS=(
  # "blocks_ranking_rgb"
  "lift_pot"
  "place_can_basket"
  "place_dual_shoes"
  # "put_object_cabinet"
  # "scan_object"
)

CONFIG="franka_clean"
MODEL="pi0_base_ur5_robotwin_lora_ours"
SEED=0
GPU=0

TOTAL=${#TASKS[@]}
CURRENT=0

echo -e "${C_BLUE}Starting evaluation flow: ${TOTAL} tasks${C_RESET}"
echo

for task in "${TASKS[@]}"; do
  CURRENT=$((CURRENT + 1))
  echo -e "${C_YELLOW}[${CURRENT}/${TOTAL}]${C_RESET} Evaluating: ${C_BLUE}${task}${C_RESET}"
  
  if bash eval.sh "${task}" "${CONFIG}" "${MODEL}" "${CONFIG}" "${SEED}" "${GPU}"; then
    echo -e "${C_GREEN}[${CURRENT}/${TOTAL}]${C_RESET} Completed: ${task}"
  else
    echo -e "${C_RED}[${CURRENT}/${TOTAL}]${C_RESET} Failed: ${task}"
    exit 1
  fi
  echo
done

echo -e "${C_GREEN}All tasks completed successfully!${C_RESET}"