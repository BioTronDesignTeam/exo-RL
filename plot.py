import numpy as np
import matplotlib.pyplot as plt
from enum import Enum

class JOINT_NAMES(Enum):
    L_HIP = "Left Hip"
    R_HIP = "Right HIP"
    L_KNEE = "Left Knee"
    R_KNEE = "Right Knee"

COLORS = {
    JOINT_NAMES.L_HIP: "#1f77b4",
    JOINT_NAMES.R_HIP: "#ff7f0e",
    JOINT_NAMES.L_KNEE: "#2ca02c",
    JOINT_NAMES.R_KNEE: "#d62728"
}

def _gait_percent(n):
    """Return x-axis as 0–100% gait cycle."""
    return np.linspace(0, 100, n)

# joint: 1 - L-Hip, 2 - R-Hip, 3 - L-Knee, 4 - R-Knee
def plot_angles(desired_angles, sim_angles, episode, joint: JOINT_NAMES):
    """One figure per joint: desired vs sim angle over % gait cycle."""
    x = _gait_percent(len(desired_angles))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, desired_angles, label="Desired gait pattern", color=COLORS[joint], lw=2)
    ax.plot(x, sim_angles, label="Trained exoskeleton", color=COLORS[joint], lw=2, ls="--", alpha=0.7)
    ax.set_title(f"{joint.value} Angle  (Episode {episode})")
    ax.set_xlabel("Gait Cycle (%)")
    ax.set_ylabel("Angle (deg)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"result/ep{episode}_angle_{joint.value.lower().replace(' ','_')}.png", dpi=150)


# joint: 1 - L-Hip, 2 - R-Hip, 3 - L-Knee, 4 - R-Knee
def plot_torques(torques, episode, joint: JOINT_NAMES):
    """One figure per joint: torque over % gait cycle."""
    t = np.array(torques)
    x = _gait_percent(len(t))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, t, color=COLORS[joint], lw=2)
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.set_title(f"{joint.value} Torque  (Episode {episode})")
    ax.set_xlabel("Gait Cycle (%)")
    ax.set_ylabel("Torque (Nm)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"result/ep{episode}_torque_{joint.value.lower().replace(' ','_')}.png", dpi=150)


def plot_rewards(rewards, episode):
    """Reward over % gait cycle."""
    r = np.array(rewards)
    x = _gait_percent(len(r))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, r, color="steelblue", lw=2)
    ax.fill_between(x, r, alpha=0.15, color="steelblue")
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.set_title(f"Reward  (Episode {episode})")
    ax.set_xlabel("Gait Cycle (%)")
    ax.set_ylabel("Reward")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"result/ep{episode}_reward.png", dpi=150)