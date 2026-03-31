import numpy as np

from mock_data import MockData
from ddpg.agent import Agent
from utils import ff_torque, clamp, compute_reward
from sim import Sim, app

from plot import plot_angles, plot_rewards, plot_torques, JOINT_NAMES

# launch a script with isaacsim using isim.bat: ex) isim.bat main.py

# process mock data
data = MockData()
gait_trajectory = data.get_trajectory(subject_id=4)

sim = Sim(dt=0.005) 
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
W_ACTION = 1.5 # higher W_ACTION -> more explore range
VEL_GAIN = 10
LEARN_EVERY = 4 # learn every 4 steps
MAX_STEPS = len(gait_trajectory)
JOINTS = [2, 3, 4, 5, 6, 7, 8, 9] # exclude chassie joints
TORQUE_JOINTS = [6, 7, 8, 9] # output torque for cyclodial and lower leg joints
MAX_EPISODES = 5 # TODO: configure number of episodes to run
MAX_TORQUE = 50

score_history = []
episode = 0
step = 0
score = 0
done = False
gait_iter = iter(gait_trajectory)
gait_data = None
observation = None
prev_angles = None
prev_torques = np.zeros(4, dtype=np.float32)
joint_vel = None

# used for plotting
desired_left_knee_angles = []
desired_right_knee_angles = []
desired_left_hip_angles = []
desired_right_hip_angles = []
sim_left_knee_angles = []
sim_right_knee_angles = []
sim_left_hip_angles = []
sim_right_hip_angles = []
left_knee_torques = []
right_knee_torques = []
left_hip_torques = []
right_hip_torques = []
rewards = []

left_hip_ff = 0
left_knee_ff = 0
right_hip_ff = 0
right_knee_ff = 0

sim.reset(reset_robot=False)
sim.robot.set_velocities(np.zeros((1, 6)))

while app.is_running():
    app.update()

    # pin exo at air every frame 
    sim.robot.set_world_poses(
        positions=np.array([[0, 0, 1]]),
        orientations=np.array([[1, 0, 0, 0]])
    )
    sim.robot.set_velocities(velocities=np.zeros((1, 6)))

    if done:
        # one episode is done. reset and start all over again
        gait_iter = iter(gait_trajectory)
        prev_angles = None
        prev_torques = np.zeros(4, dtype=np.float32)
        sim.reset(reset_robot=True)
        score = 0
        step  = 0
        done  = False
        episode += 1
    else:
        prev_angles = gait_data
        # fetch a gait data from trajectory
        gait_data = next(gait_iter, None)

        if gait_data is None:
            gait_iter = iter(gait_trajectory)
            gait_data = next(gait_iter)

        if prev_angles is None:
            angle_diff = gait_data
        else:
            angle_diff = gait_data - prev_angles
        
        # TODO: get velocity from real sensors
        angle_diff = np.deg2rad(angle_diff)
        # vel unit: rps
        left_knee_vel  = angle_diff[0] / sim.dt
        left_hip_vel   = angle_diff[1] / sim.dt
        right_knee_vel = angle_diff[2] / sim.dt
        right_hip_vel  = angle_diff[3] / sim.dt
        joint_vel = [right_hip_vel, left_hip_vel, right_knee_vel, left_knee_vel]
        
        # update for plotting
        desired_left_knee_angles.append(gait_data[0])
        desired_left_hip_angles.append(gait_data[1])
        desired_right_knee_angles.append(gait_data[2])
        desired_right_hip_angles.append(gait_data[3])

        # compute feedforward torque
        left_knee_ff  = clamp(ff_torque(left_knee_vel, VEL_GAIN), -MAX_TORQUE, MAX_TORQUE)
        left_hip_ff   = clamp(ff_torque(left_hip_vel, VEL_GAIN), -MAX_TORQUE, MAX_TORQUE)
        right_knee_ff = clamp(ff_torque(right_knee_vel, VEL_GAIN), -MAX_TORQUE, MAX_TORQUE)
        right_hip_ff  = clamp(ff_torque(right_hip_vel, VEL_GAIN), -MAX_TORQUE, MAX_TORQUE)

        # get current states (observation)
        raw_state = sim.get_robot_states()
        observation = np.concatenate([
            raw_state.positions[0, JOINTS],
            raw_state.velocities[0, JOINTS]
        ])
        # get assistive torque to the current states
        action = agent.choose_action(observation)
        #print(action)

        # further calculate assistive torques in our way, fusing with action torque:
        torques = np.zeros((1, sim.robot.num_joints))
        # left hip joint
        torques[0, 7] = W_FF * left_hip_ff + W_ACTION * action[0]
        # right hip joint
        torques[0, 6] = W_FF * right_hip_ff + W_ACTION * action[1]
        # left knee joint
        torques[0, 9] = W_FF * (left_knee_ff - left_hip_ff) + W_ACTION * action[2]
        # right knee joint
        torques[0, 8] = W_FF * (right_knee_ff - right_hip_ff) + W_ACTION * action[3]

        # add compensation torque back so that sim can reflect 
        torques[0, 9] += left_hip_ff
        torques[0, 8] += right_hip_ff

        left_knee_torques.append(torques[0, 9])
        right_knee_torques.append(torques[0, 8])
        left_hip_torques.append(torques[0, 7])
        right_hip_torques.append(torques[0, 6])

        sim.robot_apply_torque(torques)
        #print(sim.robot.get_applied_joint_efforts())

        # get resulting states
        raw_new = sim.get_robot_states()
        sim_angles = raw_new.positions[0, TORQUE_JOINTS] # mock gait data available only for 4 joints
        sim_vel = raw_new.velocities[0, TORQUE_JOINTS] 

        # subtract upper body compensation torque as we intended, for accurate reward calculation
        torques[0, 9] -= left_hip_ff
        torques[0, 8] -= right_hip_ff

        # compute reward to the current action
        if step == 0:
            prev_torques = torques[0, TORQUE_JOINTS]
        reward = compute_reward(
            np.deg2rad(gait_data), sim_angles, joint_vel, sim_vel, torques[0, TORQUE_JOINTS], prev_torques
        )
        score += reward


        # update for plotting
        sim_left_hip_angles.append(sim_angles[1])
        sim_right_hip_angles.append(sim_angles[0])
        sim_left_knee_angles.append(sim_angles[3])
        sim_right_knee_angles.append(sim_angles[2])
        rewards.append(reward)
        
        # new state
        new_observation = np.concatenate([
            raw_new.positions[0, JOINTS],
            raw_new.velocities[0, JOINTS]
        ])

        step += 1
        done = (step >= MAX_STEPS)
        agent.record(observation, action, reward, new_observation, int(done))
        observation = new_observation
        # update previous torques
        prev_torques = torques[0, TORQUE_JOINTS]

        agent.learn()

        if done:
            # save scores
            score_history.append(score)
            print(f"Episode {episode} | Score: {score:.2f} | Avg: {np.mean(score_history[-25:]):.2f}")
            if step % LEARN_EVERY == 0:
                agent.save_modules()
            if episode == MAX_EPISODES:
                break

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

plot_torques(left_knee_torques, episode=MAX_EPISODES, joint=JOINT_NAMES.L_KNEE)
plot_torques(left_hip_torques, episode=MAX_EPISODES, joint=JOINT_NAMES.L_HIP)
plot_torques(right_knee_torques, episode=MAX_EPISODES, joint=JOINT_NAMES.R_KNEE)
plot_torques(right_knee_torques, episode=MAX_EPISODES, joint=JOINT_NAMES.R_HIP)

app.close()