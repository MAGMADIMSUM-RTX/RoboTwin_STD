import json
import os
import glob
import numpy as np

fruit_dir = "assets/objects/103_fruit"
files = glob.glob(os.path.join(fruit_dir, "model_data*.json"))

default_scale = [0.035, 0.035, 0.035]
default_transform = np.eye(4).tolist()

for fpath in files:
    with open(fpath, "r") as f:
        data = json.load(f)
    
    if "scale" not in data:
        data["scale"] = default_scale
    if "transform_matrix" not in data:
        data["transform_matrix"] = default_transform
    if "contact_points_pose" not in data:
        # Add some default contact points? 
        # For now leave empty to avoid crash on key access, but grasping might need them.
        # Let's add 6 generic grasp points (front, back, left, right, top, bottom)
        # But we need to know the bounds.
        data["contact_points_pose"] = []
    if "functional_matrix" not in data:
        data["functional_matrix"] = []
    if "target_pose" not in data:
        data["target_pose"] = []
        
    with open(fpath, "w") as f:
        json.dump(data, f, indent=4)
    
    print(f"Updated {fpath}")
