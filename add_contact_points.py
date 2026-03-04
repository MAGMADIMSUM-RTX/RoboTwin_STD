
import json
import os
import glob
import numpy as np

fruit_dir = "assets/objects/103_fruit"
files = glob.glob(os.path.join(fruit_dir, "model_data*.json"))

# Contact points from 001_bottle (simplified/generic)
# 4 grasp directions: front, back, left, right (approximate)
contact_points = [
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ],
    [
        [0.0, -1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ],
    [
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ],
    [
        [0.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ]
]

for fpath in files:
    with open(fpath, "r") as f:
        data = json.load(f)
    
    # Always update contact points if they are empty
    if "contact_points_pose" not in data or not data["contact_points_pose"]:
        data["contact_points_pose"] = contact_points
        print(f"Added contact points to {fpath}")
        
        with open(fpath, "w") as f:
            json.dump(data, f, indent=4)
    else:
        print(f"Skipping {fpath} (already has contact points)")
