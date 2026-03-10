from omni.isaac.core import World

class Sim:
    def __init__(self):
        self.world = World()
        self.robot = None
        self.state_dim = 10 # 4 left & right joint angles + 4 joint velolcities  + 6-axis IMU (gyro & accel) = 10
        self.action_dim = 4 # output torque for all joints (left and right hip and knee joints) 

    def setup_scene(self):
        app = SimulationApp({"headless": True})

    def reset(self):
        self.world.reset()
        return self.get_state()
    
    def step(self, action):
        self.robot.apply_torque(action)
        self.world.step(render=True)
        state = self.get_state()
        reward = self.compute_reward(state, action)
        done = self.check_done(state)
        return state, reward, done