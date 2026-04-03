# add additional libraries from venv
# to install additional libraries to isaacsim python venv:
#   C:\Users\NexusUser\IsaacLab\_isaac_sim\kit\python\python.exe -m pip install [library names]
import os
import torch
import numpy as np
from isaacsim import SimulationApp

# starts the simulation with GUI open
# must initialize SimulationApp first to import apis below
app = SimulationApp({"headless": False})

from isaacsim.core.api import World
from isaacsim.core.prims import Articulation
from isaacsim.core.cloner import GridCloner
from isaacsim.core.utils.types import JointsState, ArticulationActions
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.viewports import set_camera_view
from isaacsim.core.utils.prims import create_prim

class Sim:
    def __init__(self, dt=0.005):
        self.dt = dt

    def setup_scene(self):
        # create the simulation world
        self.world = World(stage_units_in_meters=1.0)
        self.world.scene.add_default_ground_plane()
        self.world.set_simulation_dt(physics_dt=self.dt)

        # load exo usd
        self.asset_path = os.path.join(
            os.getcwd(), "model", "assembly-usd", "MK1_FB900_Full_Body_Assembly_Flattned7.usd")
        print("Loading USD from:", self.asset_path)

        self.robot_prim = add_reference_to_stage(
            usd_path=self.asset_path,
            prim_path="/World/Exo"
        )

        # create an Articulation object for robot control
        self.robot : Articulation = Articulation(prim_paths_expr="/World/Exo", name="Exo")
        assert self.robot
  
        ## set camera view
        set_camera_view(
            eye=[5.0, 0, 1.5], target=[0.00, 0.00, 1.00], camera_prim_path="/OmniverseKit_Persp"
        )  

        # add light
        create_prim(
            prim_path="/World/Light", 
            prim_type="SphereLight",
            position=[1.0, 1.0, 1.0],
            attributes={
                "inputs:radius": 0.01,
                "inputs:intensity": 5e3,
                "inputs:color": (1.0, 0.0, 1.0)
            })
        
    def reset(self, reset_robot: bool = False):
        if self.world:
            self.world.reset()
        if reset_robot and self.robot:
            self.robot.post_reset()

    def robot_apply_torque(self, joint_torques):
        if self.robot:
            self.robot.set_joint_efforts(efforts=joint_torques)

    def robot_apply_action(self, action: ArticulationActions):
        if self.robot:
            self.robot.apply_action(action)

    def get_robot_states(self) -> JointsState:
        return self.robot.get_joints_state()
    

class VecSim:
    def __init__(self, num_envs=64, spacing=3.0, dt=0.005):
        self.num_envs = num_envs
        self.spacing = spacing
        self.dt = dt

        self.world = None
        self.robots = None
        self.robot = None          # alias so old main code still works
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

        # old main uses sim.robot, so alias it
        self.robot = self.robots

        self.world.reset()
        self.robots.initialize()

        # Number of joints / dofs
        # depending on Isaac version, one of these may exist
        if hasattr(self.robots, "num_joints"):
            self.num_joints = self.robots.num_joints
        elif hasattr(self.robots, "num_dof"):
            self.num_joints = self.robots.num_dof
        else:
            # fallback from state shape
            js = self.robots.get_joints_state()
            self.num_joints = js.positions.shape[1]
        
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
        self.robot.set_world_poses(
            positions=self.default_positions,
            orientations=self.default_orientations
        )
        self.robot.set_velocities(self.default_root_velocities)

    def reset(self, reset_robot: bool = False):
        """
        Kept compatible with old main signature:
            sim.reset(reset_robot=False)
            sim.reset(reset_robot=True)
        """
        if self.world is not None:
            self.world.reset()

        if reset_robot and self.robot is not None:
            # post_reset usually restores articulation defaults
            if hasattr(self.robot, "post_reset"):
                self.robot.post_reset()

        # Re-apply the pinned default root pose / velocity
        if self.robot is not None:
            self.robot.set_world_poses(
                positions=self.default_positions,
                orientations=self.default_orientations
            )
            self.robot.set_velocities(self.default_root_velocities)

    def robot_apply_torque(self, joint_torques):
        """
        Accepts torques as numpy or torch with shape [num_envs, num_joints].
        """
        if self.robot is None:
            return

        if isinstance(joint_torques, np.ndarray):
            joint_torques = torch.tensor(joint_torques, dtype=torch.float32)

        self.robot.set_joint_efforts(joint_torques)

        # Advance physics one step so torque has an effect
        # self.world.step(render=False)

    def get_robot_states(self):
        """
        Returns the same object style your old main expects:
            raw_state.positions
            raw_state.velocities
        """
        return self.robot.get_joints_state()
