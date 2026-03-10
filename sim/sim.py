from isaacsim.core.api.world import World
from isaacsim.core.api.robots import Robot
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import JointsState, ArticulationAction
import os

class Sim:
    def __init__(self):
        pass

    async def setup_scene(self):
        self.world = World()
        await self.world.initialize_simulation_context_async()
        self.asset_path = os.path.join(os.getcwd(), 'model', 'assembly', 'urdf', 'MK1_FB900_Full_Body_Assembly_Flattned4.urdf')
        print('Loading urdf from: ', self.asset_path) 
        self.robot_prim = add_reference_to_stage(usd_path=self.asset_path, prim_path='World/Exo')
        self.robot = Robot(prim_path='World/Exo', name='Exo')

    def reset(self):
        self.world.reset()
        self.robot.post_reset()
    
    def robot_apply_torque(self, joint_torques):
        self.robot.set_joint_efforts(efforts=joint_torques)
      
    def robot_apply_action(self, action: ArticulationAction):
        self.robot.apply_action(action)
 
    def get_robot_states(self) -> JointsState:
        return self.robot.get_joints_state() # get joint positions and velocities