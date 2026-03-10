import numpy as np

def ff_torque(joint_angle_deg: float, l_com: float, mass_kg):
    return 9.8 * mass_kg * np.deg2rad(joint_angle_deg) * l_com

def compute_reward(sim_angles, actual_angles, sim_vel, actual_vel, total_torque):
    w_angle = 0.1
    w_vel = 0.1
    w_torque = 0.1

    angle_error = np.sum((sim_angles - actual_angles)**2)
    vel_error = np.sum((sim_vel - actual_vel)**2)
    torque = total_torque**2 # penalize large torque

    return - (w_angle * angle_error + w_vel * vel_error + w_torque * torque)