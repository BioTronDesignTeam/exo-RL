import numpy as np

def ff_torque(angular_vel: float, gain: float = 1):
    return gain * angular_vel

# TODO: receive actual velocity from real sensors
def compute_reward(desired_angles, actual_angles, desired_vel, actual_vel, torques):
    angle_error = np.sum((desired_angles - actual_angles) ** 2)
    vel_error = np.sum((desired_vel - actual_vel) ** 2)
    torque = np.sum(torques ** 2)
    #print(f"angle_error: {angle_error:.3f}| vel_error: {vel_error:.3f} | torque: {torque:.3f}")  
    reward = -(0.5 * angle_error + 0.3 * vel_error + 0.3 * torque)
    return reward

def clamp(value: float, min: float, max: float) -> float:
    if value < min:
        return min
    if value > max:
        return max
    return value