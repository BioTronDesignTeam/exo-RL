import numpy as np

def ff_torque(angular_vel: float, gain: float = 1):
    return gain * angular_vel

# TODO: receive actual velocity from real sensors
def compute_reward(desired_angles, actual_angles, desired_vel, actual_vel, torques, prev_torques):
    n = len(desired_angles)
    max_torque = 50
    torque_norm = torques / max_torque
    prev_torque_norm = prev_torques/ max_torque

    angle_error = np.sum(np.abs(desired_angles - actual_angles)) / n
    vel_error = np.sum(np.abs(desired_vel - actual_vel)) / n
    torque_mag = np.sum(torque_norm) / n
    torque_smooth = np.sum(np.abs(torque_norm - prev_torque_norm)) / n
    #print(f"angle_error: {angle_error:.3f} | vel_error: {vel_error:.3f} | torque: {torque_mag:.3f} | torque change: {torque_smooth:.3f}")  
    reward = -(1.2 * angle_error + 1.2 * vel_error + 1.0 * torque_mag + torque_smooth * 1.0)
    return reward

def clamp(value: float, min: float, max: float) -> float:
    if value < min:
        return min
    if value > max:
        return max
    return value