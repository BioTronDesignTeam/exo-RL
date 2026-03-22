import numpy as np

def ff_torque(joint_angle_deg: float, l_com: float, mass_kg):
    return 9.8 * mass_kg * np.deg2rad(joint_angle_deg) * l_com

# TODO: receive actual velocity from real sensors
def compute_reward(sim_angles, actual_angles, total_torque):
    angle_error = np.sum((sim_angles - np.deg2rad(actual_angles)) ** 2)
    #vel_error = np.sum((sim_vel- actual_vel) ** 2)
    torque = np.sum(total_torque ** 2)
    # print(f"angle_error: {angle_error:.3f} | torque: {torque:.3f}")  
    reward = -(0.5 * angle_error + 0.5 * torque)
    return reward