import sys
import os

# add additional libraries from venv
sys.path.append(r"C:/Users/NexusUser/Desktop/BIOTRON/exo-RL/.venv/Lib/site-packages")

from isaacsim import SimulationApp

# starts the simulation with GUI open
# must initialize SimulationApp first to import apis below
app = SimulationApp({"headless": False})

from isaacsim.core.api import World
from isaacsim.core.prims import Articulation
from isaacsim.core.utils.types import JointsState, ArticulationActions
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.viewports import set_camera_view

class Sim:
    def __init__(self):
        self.world = None
        self.robot = None
        self.robot_prim = None
        self.asset_path = None

    def setup_scene(self):
        # create the simulation world
        self.world = World(stage_units_in_meters=1.0)
        self.world.scene.add_default_ground_plane()

        # load exo usd
        self.asset_path = os.path.join(
            os.getcwd(), "model", "assembly-usd", "MK1_FB900_Full_Body_Assembly_Flattned4.usd")
        print("Loading USD from:", self.asset_path)

        # add robot to the world 
        add_reference_to_stage(
            usd_path=self.asset_path,
            prim_path="/World/Exo"
        )

        # create an Articulation object for robot control
        self.robot = Articulation(prim_paths_expr="/World/Exo", name="Exo")

        # set camera view
        set_camera_view(
            eye=[5.0, 0.0, 1.5], target=[0.00, 0.00, 1.00], camera_prim_path="/OmniverseKit_Persp"
        )  
    
    def update(self):
        while app.is_running():
            app.update()

    def close(self):
        app.close()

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

    def get_robot_states(self) -> JointsState | None:
        if self.robot:
            return self.robot.get_joints_state()
        return None