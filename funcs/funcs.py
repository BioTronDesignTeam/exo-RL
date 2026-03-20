import numpy as np

def ff_torque(joint_angle_deg: float, l_com: float, mass_kg):
    return 9.8 * mass_kg * np.deg2rad(joint_angle_deg) * l_com

def compute_reward(sim_angles, actual_angles, sim_vel, actual_vel, total_torque):
    sim_angles    = np.array(sim_angles).flatten()
    actual_angles = np.array(actual_angles).flatten()
    sim_vel       = np.array(sim_vel).flatten()
    actual_vel    = np.array(actual_vel).flatten()
    total_torque  = np.array(total_torque).flatten()

    n = min(len(sim_angles), len(actual_angles))
    m = min(len(sim_vel), len(actual_vel))

    angle_error = np.sum((sim_angles[:n] - actual_angles[:n]) ** 2)
    vel_error   = np.sum((sim_vel[:m]    - actual_vel[:m])    ** 2)
    torque      = np.sum(total_torque ** 2)

    # clip to prevent explosion
    angle_error = np.clip(angle_error, 0, 100)
    vel_error   = np.clip(vel_error,   0, 100)
    torque      = np.clip(torque,      0, 100)
    
    reward = -(0.2 * angle_error + 0.3 * vel_error + 0.5 * torque)
    return reward