
import sys
import os
import numpy as np
import yaml
import importlib
from pathlib import Path

# Add project root to path
sys.path.append(os.getcwd())

from envs._GLOBAL_CONFIGS import CONFIGS_PATH

def load_config(task_name, task_config_name="test_task"):
    config_path = os.path.join("task_config", f"{task_config_name}.yml")
    with open(config_path, "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    args['task_name'] = task_name

    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")

    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(embodiment_type):
        robot_file = _embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise Exception("missing embodiment files")
        return robot_file

    if len(embodiment_type) == 1:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise Exception("number of embodiment config parameters should be 1 or 3")

    def get_embodiment_config(robot_file):
        robot_config_file = os.path.join(robot_file, "config.yml")
        with open(robot_config_file, "r", encoding="utf-8") as f:
            embodiment_args = yaml.load(f.read(), Loader=yaml.FullLoader)
        return embodiment_args

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])
    
    return args

def test_task():
    task_name = "put_fruit_in_basket"
    print(f"Loading config for {task_name}...")
    args = load_config(task_name)
    
    # Override seed if needed to reproduce specific error
    args["seed"] = 3
    
    print("Initializing task module...")
    envs_module = importlib.import_module(f"envs.{task_name}")
    env_class = getattr(envs_module, task_name)
    task = env_class()
    
    print("Setting up demo...")
    # setup_demo calls _init_task_env_ which takes kwargs
    # We pass the loaded args as kwargs
    task.setup_demo(is_test=True, **args)
    
    print("Playing once...")
    try:
        info = task.play_once()
        print("Play once finished. Info:", info)
    except Exception as e:
        print(f"Error during play_once: {e}")
        import traceback
        traceback.print_exc()
    
    print("Checking success...")
    try:
        success = task.check_success()
        print("Success:", success)
    except Exception as e:
         print(f"Error during check_success: {e}")
    
    # Close task to release resources
    task.close()

if __name__ == "__main__":
    test_task()
