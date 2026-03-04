
import sapien.core as sapien
import numpy as np
from envs.utils.rand_create_actor import rand_create_actor
from envs.utils.create_actor import create_actor

# Mock scene
class MockScene:
    def __init__(self):
        self.engine = sapien.Engine()
        self.scene = self.engine.create_scene()
        self.default_physical_material = self.scene.create_physical_material(1, 1, 0)
        self.table_z_bias = 0
    
    def create_actor_builder(self):
        return self.scene.create_actor_builder()
        
    def add_entity(self, entity):
        self.scene.add_entity(entity)

scene = MockScene()

print("Testing 103_fruit...")
for i in range(7):
    actor = create_actor(
        scene=scene,
        pose=sapien.Pose(),
        modelname="103_fruit",
        model_id=i,
        scale=(1,1,1),
        convex=True
    )
    if actor is None:
        print(f"Failed to create 103_fruit id={i}")
    else:
        print(f"Successfully created 103_fruit id={i}")

print("\nTesting 110_basket...")
for i in range(2):
    actor = create_actor(
        scene=scene,
        pose=sapien.Pose(),
        modelname="110_basket",
        model_id=i,
        scale=(1,1,1),
        convex=True
    )
    if actor is None:
        print(f"Failed to create 110_basket id={i}")
    else:
        print(f"Successfully created 110_basket id={i}")
