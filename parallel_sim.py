import os
import torch
import numpy as np
from isaacsim import SimulationApp

app = SimulationApp({"headless": False})

from isaacsim.core.api import World
from isaacsim.core.prims import Articulation
from isaacsim.core.cloner import GridCloner
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.prims import create_prim

class VecSim:
    def __init__(self, num_envs=64, spacing=3.0, dt=0.005):
        self.num_envs = num_envs
        self.spacing = spacing
        self.dt = dt

        self.world = None
        self.robots = None
        self.num_joints = None
        self.asset_path = None

        # store default root state for all envs
        self.default_positions = None
        self.default_orientations = None
        self.default_root_velocities = None

    def setup_scene(self):
        #Create simulation in world
        self.world = World(stage_units_in_meters=1.0)
        self.world.scene.add_default_ground_plane()
        self.world.set_simulation_dt(physics_dt=self.dt)

        #load exo model
        self.asset_path = os.path.join(
            os.getcwd(),
            "model",
            "assembly-usd",
            "MK1_FB900_Full_Body_Assembly_Flattned7.usd"
        )
        print("Loading USD from:", self.asset_path)

        # Base env
        base_env_path = "/World/envs/env_0"
        base_robot_path = f"{base_env_path}/Exo"

        # Add one robot to stage
        add_reference_to_stage(
            usd_path=self.asset_path,
            prim_path=base_robot_path
        )

        # Clone env_0 to env_1 ... env_{N-1}
        cloner = GridCloner(spacing=self.spacing)
        env_paths = [f"/World/envs/env_{i}" for i in range(self.num_envs)]

        cloner.define_base_env(base_env_path)
        cloner.clone(
            source_prim_path=base_env_path,
            prim_paths=env_paths,
            replicate_physics=False
        )
        # create physics scene (not auto-created with replicate_physics=False)
        create_prim(
            prim_path="/World/PhysicsScene",
            prim_type="PhysicsScene",
        )

        # filter collisions between environments
        cloner.filter_collisions(
            "/World/PhysicsScene",
            "/World/collisions",
            env_paths
        )

        # One articulation view over all robots
        self.robots = Articulation(
            prim_paths_expr="/World/envs/env_.*/Exo",
            name="ExoView"
        )
        assert self.robots is not None
        self.world.reset()
        self.robots.initialize()
        self.num_joints = self.robots.num_joints
      
        # Default root pose/velocity for all envs
        # compute grid offsets matching GridCloner layout
        num_per_row = int(np.ceil(np.sqrt(self.num_envs)))
        self.default_positions = np.zeros((self.num_envs, 3), dtype=np.float32)
        for i in range(self.num_envs):
            self.default_positions[i, 0] = (i % num_per_row) * self.spacing
            self.default_positions[i, 1] = (i // num_per_row) * self.spacing
            self.default_positions[i, 2] = 1.0  # height above ground

        self.default_orientations = np.zeros((self.num_envs, 4), dtype=np.float32)
        self.default_orientations[:, 0] = 1.0  # quaternion [w, x, y, z]

        self.default_root_velocities = np.zeros((self.num_envs, 6), dtype=np.float32)

        # Set initial root state
        self.robots.set_world_poses(
            positions=self.default_positions,
            orientations=self.default_orientations
        )
        self.robots.set_velocities(self.default_root_velocities)

    def reset(self, reset_robot: bool = False):
        """
        Reset simulation world.
        Reset robot too if reset_robot is True.
        Otherwise, don't.
        """
        assert self.world and self.robots
        self.world.reset()

        if reset_robot:
            self.robots.post_reset()

        # Re-apply the pinned default root pose / velocity
    
        self.robots.set_world_poses(
            positions=self.default_positions,
            orientations=self.default_orientations
        )
        self.robots.set_velocities(self.default_root_velocities)

    def robot_apply_torque(self, joint_torques):
        """
        Accepts torques as numpy or torch with shape [num_envs, num_joints].
        """
        assert self.robots

        if isinstance(joint_torques, np.ndarray):
            joint_torques = torch.tensor(joint_torques, dtype=torch.float32)

        self.robots.set_joint_efforts(joint_torques)

        # Advance physics one step so torque has an effect
        # self.world.step(render=False)

    def get_robot_states(self):
        """
        Returns the same object style your old main expects:
            raw_state.positions
            raw_state.velocities
        """
        assert self.robots
        return self.robots.get_joints_state()
