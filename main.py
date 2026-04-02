import numpy as np

from data import MockData
from ddpg.agent import Agent
from utils import ff_torque, clamp, compute_reward
from sim import Sim, app, VecSim

from plot import plot_angles, plot_rewards, plot_torques, JOINT_NAMES

# launch a script with isaacsim using isim.bat: ex) isim.bat main.py

# process mock data
data = MockData()
gait_trajectory = data.get_trajectory(subject_id=4)

NUM_ENVS=16
sim = VecSim(dt=0.005,num_envs=NUM_ENVS) 
sim.setup_scene()

# input size:  16 = 8 joint angles + 8 joint angular velocity
# number of output (action): 4 torques for knee and hip joints
# joints info:
# ['Left_HChassie_Joint', 'Righ_HChassie_Joint'
#  'Left_Hip_Shaft_Joint', 'Right_Hip_Shaft_Joint', 
#  'Left_Hip_Cycloidal_Joint', 'Right_Hip_Cycloidal_Joint', 
#  'Left_UpperLegs_Joint', 'Right_UpperLeggs_Joint', 
#  'Left_LowerLegs_Joint', 'Right_LowerLegs_Joint']

agent = Agent(actor_learning_rate=1e-4, critic_learning_rate=1e-3, 
              input_size=16, tau=0.001, batch_size=64, layer1_size=400, layer2_size=300, num_actions=4)

np.random.seed(0)

# constants
W_FF = 0.5
W_ACTION = 0.8
VEL_GAIN = 10
LEARN_EVERY = 4 # learn every 4 steps
MAX_STEPS = len(gait_trajectory)
JOINTS = [2, 3, 4, 5, 6, 7, 8, 9] # exclude chassie joints
TORQUE_JOINTS = [6, 7, 8, 9] # output torque for cyclodial and lower leg joints
MAX_EPISODES = 5# TODO: configure number of episodes to run
MAX_TORQUE = 20

score_history = []
episode = 0
step = 0
scores = np.zeros(NUM_ENVS,dtype=np.float32)
dones = np.zeros(NUM_ENVS, dtype=bool)
# each env gets its own gait iterator/state
gait_iters = [iter(gait_trajectory) for _ in range(NUM_ENVS)]
gait_data = [None for _ in range(NUM_ENVS)]
prev_angles = [None for _ in range(NUM_ENVS)]
joint_vel = np.zeros((NUM_ENVS, 4), dtype=np.float32)

observation = None

# used for plotting
desired_left_knee_angles = []
desired_right_knee_angles = []
desired_left_hip_angles = []
desired_right_hip_angles = []
sim_left_knee_angles = []
sim_right_knee_angles = []
sim_left_hip_angles = []
sim_right_hip_angles = []
rewards = []

left_hip_ff = np.zeros(NUM_ENVS, dtype=np.float32)
left_knee_ff = np.zeros(NUM_ENVS, dtype=np.float32)
right_hip_ff = np.zeros(NUM_ENVS, dtype=np.float32)
right_knee_ff = np.zeros(NUM_ENVS, dtype=np.float32)

sim.reset(reset_robot=False)
sim.robots.set_velocities(velocities=np.zeros((NUM_ENVS, 6), dtype=np.float32))

while app.is_running():
    app.update()

    # pin exo at air every frame 
    sim.robots.set_world_poses(
        positions=np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (NUM_ENVS, 1)),
        orientations=np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (NUM_ENVS, 1))
    )
    sim.robots.set_velocities(velocities=np.zeros((NUM_ENVS, 6), dtype=np.float32))

    # if the synchronized rollout finished, reset all envs together
    if np.all(dones):
        score_history.append(float(np.mean(scores)))
        print(f"Episode {episode} | Avg Score Across Envs: {np.mean(scores):.2f} | Avg(Last 25): {np.mean(score_history[-25:]):.2f}")

        if step % LEARN_EVERY == 0:
            agent.save_modules()

        episode += 1
        if episode >= MAX_EPISODES:
            break

        gait_iters = [iter(gait_trajectory) for _ in range(NUM_ENVS)]
        gait_data = [None for _ in range(NUM_ENVS)]
        prev_angles = [None for _ in range(NUM_ENVS)]
        joint_vel = np.zeros((NUM_ENVS, 4), dtype=np.float32)
        scores[:] = 0.0
        dones[:] = False
        step = 0
        sim.reset(reset_robot=True)
        continue

    # advance desired trajectory for each env
    for env_id in range(NUM_ENVS):
        if dones[env_id]:
            continue

        prev_angles[env_id] = gait_data[env_id]
        # fetch a gait data from trajectory
        gait_data[env_id] = next(gait_iters[env_id], None)

        if gait_data[env_id] is None:
            dones[env_id] = True
            continue

        if prev_angles[env_id] is None:
            angle_diff = gait_data[env_id]
        else:
            angle_diff = gait_data[env_id] - prev_angles[env_id]
        
        # TODO: get velocity from real sensors
        angle_diff = np.deg2rad(angle_diff)
        # vel unit: rps
        left_knee_vel  = angle_diff[0] / sim.dt
        left_hip_vel   = angle_diff[1] / sim.dt
        right_knee_vel = angle_diff[2] / sim.dt
        right_hip_vel  = angle_diff[3] / sim.dt

        joint_vel[env_id] = [right_hip_vel, left_hip_vel, right_knee_vel, left_knee_vel]

        # plotting: only store env 0 so plots stay meaningful
        if env_id == 0:
            desired_left_knee_angles.append(gait_data[env_id][0])
            desired_left_hip_angles.append(gait_data[env_id][1])
            desired_right_knee_angles.append(gait_data[env_id][2])
            desired_right_hip_angles.append(gait_data[env_id][3])

        # compute feedforward torque
        left_hip_ff[env_id]   = clamp(ff_torque(left_hip_vel, VEL_GAIN), -MAX_TORQUE, MAX_TORQUE)
        left_knee_ff[env_id]  = clamp(ff_torque(left_knee_vel, VEL_GAIN), -MAX_TORQUE, MAX_TORQUE)
        right_hip_ff[env_id]  = clamp(ff_torque(right_hip_vel, VEL_GAIN), -MAX_TORQUE, MAX_TORQUE)
        right_knee_ff[env_id] = clamp(ff_torque(right_knee_vel, VEL_GAIN), -MAX_TORQUE, MAX_TORQUE)

    # get batched current states
    raw_state = sim.get_robot_states()
    observation = np.concatenate([
        raw_state.positions[:, JOINTS],
        raw_state.velocities[:, JOINTS]
    ], axis=1)   # shape: (NUM_ENVS, 16)

    # current agent still expects one observation at a time
    actions = np.zeros((NUM_ENVS, 4), dtype=np.float32)
    for env_id in range(NUM_ENVS):
        if not dones[env_id]:
            actions[env_id] = agent.choose_action(observation[env_id])

    # build torque batch
    torques = np.zeros((NUM_ENVS, sim.robot.num_joints), dtype=np.float32)

    # left hip joint
    torques[:, 7] = W_FF * left_hip_ff + W_ACTION * actions[:, 0]
    # right hip joint
    torques[:, 6] = W_FF * right_hip_ff + W_ACTION * actions[:, 1]
    # left knee joint
    torques[:, 9] = W_FF * (left_knee_ff - left_hip_ff) + W_ACTION * actions[:, 2]
    # right knee joint
    torques[:, 8] = W_FF * (right_knee_ff - right_hip_ff) + W_ACTION * actions[:, 3]

    # add compensation torque back so that sim can reflect
    torques[:, 9] += left_hip_ff
    torques[:, 8] += right_hip_ff

    # mirrored joints
    torques[:, 7] *= -1
    torques[:, 9] *= -1

    sim.robot_apply_torque(torques)

    # resulting batched states
    raw_new = sim.get_robot_states()
    sim_angles = raw_new.positions[:, TORQUE_JOINTS]   # shape: (NUM_ENVS, 4)
    sim_vel = raw_new.velocities[:, TORQUE_JOINTS]     # shape: (NUM_ENVS, 4)

    # subtract compensation back out for reward calculation
    torques[:, 8] -= left_hip_ff
    torques[:, 9] -= right_hip_ff

    # new batched observation
    new_observation = np.concatenate([
        raw_new.positions[:, JOINTS],
        raw_new.velocities[:, JOINTS]
    ], axis=1)

    # compute/store reward per env
    for env_id in range(NUM_ENVS):
        if dones[env_id]:
            continue

        reward = compute_reward(
            sim_angles[env_id],
            np.deg2rad(gait_data[env_id]),
            sim_vel[env_id],
            joint_vel[env_id],
            torques[env_id, TORQUE_JOINTS]
        )

        scores[env_id] += reward

        # plotting only env 0
        if env_id == 0:
            sim_left_hip_angles.append(sim_angles[env_id][1])
            sim_right_hip_angles.append(sim_angles[env_id][0])
            sim_left_knee_angles.append(sim_angles[env_id][3])
            sim_right_knee_angles.append(sim_angles[env_id][2])
            rewards.append(reward)

        env_done = int(step + 1 >= MAX_STEPS)
        agent.record(
            observation[env_id],
            actions[env_id],
            reward,
            new_observation[env_id],
            env_done
        )

    step += 1
    dones[:] = dones | (step >= MAX_STEPS)

    if step % LEARN_EVERY == 0:
        agent.learn()

# convert to degrees
sim_left_hip_angles = np.rad2deg(sim_left_hip_angles)
sim_right_hip_angles = np.rad2deg(sim_right_hip_angles)
sim_left_knee_angles = np.rad2deg(sim_left_knee_angles)
sim_right_knee_angles = np.rad2deg(sim_right_knee_angles)

# plot graphs
plot_angles(desired_angles=desired_left_hip_angles, sim_angles=sim_left_hip_angles, 
            episode=MAX_EPISODES, joint=JOINT_NAMES.L_HIP)
plot_angles(desired_angles=desired_right_hip_angles, sim_angles=sim_right_hip_angles, 
            episode=MAX_EPISODES, joint=JOINT_NAMES.R_HIP)
plot_angles(desired_angles=desired_left_knee_angles, sim_angles=sim_left_knee_angles, 
            episode=MAX_EPISODES, joint=JOINT_NAMES.L_KNEE)
plot_angles(desired_angles=desired_right_knee_angles, sim_angles=sim_right_knee_angles, 
            episode=MAX_EPISODES, joint=JOINT_NAMES.R_KNEE)
plot_rewards(rewards=rewards, episode=MAX_EPISODES)

app.close()
