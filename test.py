import numpy as np

from sim import Sim, app
from mock_data import MockData
from utils import ff_torque

# test anything here

sim = Sim() 
sim.setup_scene()
data = MockData()

sim.reset()

gait_trajectory = data.get_trajectory(1)
i = iter(gait_trajectory)
gait_data = None
prev_data = None

while app.is_running():
    app.update()

    sim.robot.set_world_poses(
        positions=np.array([[0, 0, 1]]),
        orientations=np.array([[1, 0, 0, 0]])
    )
    sim.robot.set_velocities(
        velocities=np.zeros((1, 6))
    )

    prev_data = gait_data
    gait_data = next(i, None)

    if gait_data is None:
        sim.reset(reset_robot=True)
        i = iter(gait_trajectory)
    else:
        if prev_data is not None:
            angle_diff = gait_data - prev_data
        else:
            angle_diff = gait_data

        #left_knee_vel  = angle_diff[0] / sim.dt
        #left_hip_vel   = angle_diff[1] / sim.dt
        #right_knee_vel = angle_diff[2] / sim.dt
        #right_hip_vel  = angle_diff[3] / sim.dt

        #left_hip_ff   = ff_torque(left_hip_vel, 0.1)
        #left_knee_ff  = ff_torque(left_knee_vel, 0.05)
        #right_hip_ff  = ff_torque(right_hip_vel, 0.1)
        #right_knee_ff = ff_torque(right_knee_vel, 0.05)

        pos = np.zeros((1, sim.robot.num_joints))
        pos[0, 6] = gait_data[3]
        pos[0, 7] = gait_data[1] 
        pos[0, 8] = gait_data[2]
        pos[0, 9] = gait_data[0] 

        sim.robot.set_joint_position_targets(positions=np.deg2rad(pos))

        #torques = np.zeros((1, sim.robot.num_joints))
        ## axies are mirrored. so add a negative sign to left torques
        #torques[0, 6] = right_hip_ff
        #torques[0, 7] = left_hip_ff * -1
        #torques[0, 8] = right_knee_ff
        #torques[0, 9] = left_knee_ff * -1

        #sim.robot_apply_torque(joint_torques=torques)
        #print(sim.robot.get_applied_joint_efforts())