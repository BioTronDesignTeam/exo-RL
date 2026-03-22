import numpy as np

from sim.sim import Sim, app
from mock_data.data import MockData
from funcs.funcs import ff_torque

sim = Sim() 
sim.setup_scene()
data = MockData()

sim.reset()

gait_trajectory = data.get_trajectory(1)
i = iter(gait_trajectory)
gait_data = None

# assume mass (kg)
mass_person = 70
mass_thigh = mass_person * 0.11 
mass_shank = mass_person * 0.045
# lengths of center of mass (m)
len_thigh_com = 0.16 
len_shank_com = 0.19 

prev_data = None

print(gait_trajectory)
while app.is_running():
    app.update()

    sim.robot.set_world_poses(
        positions=np.array([[0, 0, 1]]),
        orientations=np.array([[1, 0, 0, 0]])
    )
    sim.robot.set_velocities(
        velocities=np.zeros(6)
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
        left_knee_angle  = angle_diff[0]
        left_hip_angle   = angle_diff[1]
        right_knee_angle = angle_diff[2]
        right_hip_angle  = angle_diff[3]

        factor = 10

        left_hip_ff   = ff_torque(left_hip_angle,   len_thigh_com, mass_thigh) * factor
        left_knee_ff  = ff_torque(left_knee_angle,  len_shank_com, mass_shank) * factor
        right_hip_ff  = ff_torque(right_hip_angle,  len_thigh_com, mass_thigh) * factor
        right_knee_ff = ff_torque(right_knee_angle, len_shank_com, mass_shank) * factor

        torques = np.zeros((1, sim.robot.num_joints))
        # axies are mirrored. so add a negative sign to left torques
        torques[0, 6] = right_hip_ff * factor
        torques[0, 7] = left_hip_ff * -1 * factor
        torques[0, 8] = right_knee_ff * factor
        torques[0, 9] = left_knee_ff * -1 * factor

        sim.robot_apply_torque(joint_torques=torques)
        print(sim.robot.get_applied_joint_efforts())