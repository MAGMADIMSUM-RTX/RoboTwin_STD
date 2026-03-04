import numpy as np
import torch
import dill
import os, sys

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)
sys.path.append(parent_directory)

from pi_model import *


# ---------- Below is the customized code for ARX-X5 ----------#

# Encode observation for the model
# NOTE: ARX-X5 (and other 6DoF dual-arm embodiments) expose 14D state in env, while the trained
# pi0 config for ARX-X5 uses LeRobot-style 16D (with padded joint7). Align indices here.
# However, from norm_stats.json file, we can see while training, the actual arrangement is:
# [L1..L6, L_gripper, L7(pad=0), R1..R6, R_gripper, R7(pad=0)] but not:
# [L1..L6, L7(pad=0), L_gripper, R1..R6, R7(pad=0), R_gripper]
# so we should use the actual arrangement to map the state to the model input,
# despite the names-motor field is [L1..L6, L7(pad=0), L_gripper, R1..R6, R7(pad=0), R_gripper].

def _env14_state_to_lerobot16(state: np.ndarray) -> np.ndarray:
    """Map RoboTwin env dual-arm 14D state to LeRobot-style 16D state.

    Env 14D layout (ARX-X5, 6DoF per arm):
      [L1..L6, L_gripper, R1..R6, R_gripper]

    LeRobot 16D layout actually used by the ARX-X5 checkpoints in this repo (see norm_stats):
      [L1..L6, L_gripper, L7(pad=0), R1..R6, R_gripper, R7(pad=0)]
    """
    state = np.asarray(state, dtype=np.float32).reshape(-1)
    if state.shape[0] != 14:
        return state
    left_arm = state[0:6]
    left_gripper = state[6:7]
    right_arm = state[7:13]
    right_gripper = state[13:14]
    return np.concatenate([left_arm, left_gripper, [0.0], right_arm, right_gripper, [0.0]], axis=0)


def _lerobot16_action_to_env14(action: np.ndarray) -> np.ndarray:
    """Map LeRobot-style 16D action to RoboTwin env 14D action (drop padded joint7 per arm)."""
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    if action.shape[0] < 16:
        return action
    # LeRobot16 (ARX-X5 here): [L1..L6, Lg, L7pad, R1..R6, Rg, R7pad]
    # Env14:                 [L1..L6, Lg,      R1..R6, Rg]
    return np.concatenate([action[0:6], action[7:8], action[8:14], action[15:16]], axis=0)

# ---------- Above is the customized code for ARX-X5 ----------#

def encode_obs(observation):
    input_rgb_arr = [
        observation["observation"]["head_camera"]["rgb"],
        observation["observation"]["right_camera"]["rgb"],
        observation["observation"]["left_camera"]["rgb"],
    ]
    input_state = observation["joint_action"]["vector"]
# ---------- Below is the customized code for ARX-X5 ----------#
    # ARX-X5 (and other 6DoF dual-arm embodiments) expose 14D state in env, while the trained
    # pi0 config for ARX-X5 uses LeRobot-style 16D (with padded joint7). Align indices here.
    input_state = _env14_state_to_lerobot16(input_state)
# ---------- Above is the customized code for ARX-X5 ----------#

    return input_rgb_arr, input_state


def get_model(usr_args):
    train_config_name, model_name, checkpoint_id, pi0_step = (usr_args["train_config_name"], usr_args["model_name"],
                                                              usr_args["checkpoint_id"], usr_args["pi0_step"])
    return PI0(train_config_name, model_name, checkpoint_id, pi0_step)


def eval(TASK_ENV, model, observation):

    if model.observation_window is None:
        instruction = TASK_ENV.get_instruction()
        model.set_language(instruction)

    input_rgb_arr, input_state = encode_obs(observation)
    model.update_observation_window(input_rgb_arr, input_state)

    # ======== Get Action ========

    actions = model.get_action()[:model.pi0_step]

    for action in actions:
        # ---------- Below is the customized code for ARX-X5 ----------#

        # Align action layout with env expected dims/order.
        # When env expects 14D (6DoF/arm + grippers) but model outputs 16D (with padded joint7),
        # we must drop the padding dims, otherwise right arm dims are mis-parsed in env.take_action().
        env_action = action
        try:
            env_state_dim = int(np.asarray(observation["joint_action"]["vector"]).reshape(-1).shape[0])
        except Exception:
            env_state_dim = None
        if env_state_dim == 14:
            env_action = _lerobot16_action_to_env14(action)
            if not getattr(model, "_printed_arx_action_remap", False):
                print(
                    f"[pi0] Detected env_state_dim=14 (6DoF/arm). Remapping state 14->16 (append padded joint7=0) "
                    f"and action 16->14 (drop padded joint7). action_in_dim={np.asarray(action).reshape(-1).shape[0]}, "
                    f"action_out_dim={np.asarray(env_action).reshape(-1).shape[0]}"
                )
                model._printed_arx_action_remap = True
        # ---------- Above is the customized code for ARX-X5 ----------#

        TASK_ENV.take_action(env_action) # This is the orininal first code line. 
        observation = TASK_ENV.get_obs()
        input_rgb_arr, input_state = encode_obs(observation)
        model.update_observation_window(input_rgb_arr, input_state)

    # ============================


def reset_model(model):
    model.reset_obsrvationwindows()
