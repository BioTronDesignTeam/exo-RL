import numpy as np

from mock_data.data import MockData
from ddpg.agent import Agent
import funcs.funcs as funcs
from sim.sim import Sim, app

# launch a script with isaacsim using isim.bat: ex) isim.bat main.py

# process mock data
data = MockData()
gait_trajectory = data.get_trajectory(subject_id=1)

sim = Sim() 
sim.setup_scene()

# input size:  8 joint angles for now
# number of output (action): 4 torques for knee and hip joints
# joints info:
# ['Left_HChassie_Joint', 'Righ_HChassie_Joint'
#  'Left_Hip_Shaft_Joint', 'Right_Hip_Shaft_Joint', 
#  'Left_Hip_Cycloidal_Joint', 'Right_Hip_Cycloidal_Joint', 
#  'Left_UpperLegs_Joint', 'Right_UpperLeggs_Joint', 
#  'Left_LowerLegs_Joint', 'Right_LowerLegs_Joint']

agent = Agent(actor_learning_rate=1e-4, critic_learning_rate=1e-3, 
    input_size=8, tau=0.001, batch_size=64, layer1_size=400, layer2_size=300, num_actions=4)

learn_every = 4 # learn every 4 steps, quite frequently

np.random.seed(0)

# assume mass (kg)
mass_person = 70
mass_thigh = mass_person * 0.11 
mass_shank = mass_person * 0.045
# lengths of center of mass (m)
len_thigh_com = 0.16 
len_shank_com = 0.19 
# torque weighting
w_ff = 0.5
w_action = 0.8
MAX_STEPS = len(gait_trajectory)
JOINTS = [2, 3, 4, 5, 6, 7, 8, 9] # exclude chassie joints
TORQUE_JOINTS = [6, 7, 8, 9] # output torque for cyclodial and lower leg joints
MAX_EPISODES = 0 # TODO: configure number of episodes to run

score_history = []
episode = 0
step = 0
score = 0
done = False
gait_iter = iter(gait_trajectory)
gait_data = None
observation = None
prev_angles = None
joint_vel = None

left_hip_ff = 0
left_knee_ff = 0
right_hip_ff = 0
right_knee_ff = 0

factor = 1 # torque factor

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
            done = True
            continue

        if prev_angles is None:
            angle_diff = gait_data
        else:
            angle_diff = gait_data - prev_angles

        # TODO: get velocity from real sensors
        left_knee_angle  = angle_diff[0]
        left_hip_angle   = angle_diff[1]
        right_knee_angle = angle_diff[2]
        right_hip_angle  = angle_diff[3]

        # compute feedforward torque
        left_hip_ff   = funcs.ff_torque(left_hip_angle,   len_thigh_com, mass_thigh)
        left_knee_ff  = funcs.ff_torque(left_knee_angle,  len_shank_com, mass_shank)
        right_hip_ff  = funcs.ff_torque(right_hip_angle,  len_thigh_com, mass_thigh)
        right_knee_ff = funcs.ff_torque(right_knee_angle, len_shank_com, mass_shank)

        # get current states (observation)
        raw_state = sim.get_robot_states()
        observation = np.concatenate([
            raw_state.positions[0, JOINTS],
            #raw_state.velocities[0, JOINTS]
        ])
        # get assistive torque to the current states
        action = agent.choose_action(observation)

        # further calculate assistive torques in our way, fusing with action torque:
        torques = np.zeros((1, sim.robot.num_joints))
        # left hip joint
        torques[0, 7] = w_ff * left_hip_ff + w_action * action[0]
        # right hip joint
        torques[0, 6] = w_ff * right_hip_ff + w_action * action[1]
        # left knee joint
        torques[0, 9] = w_ff * (left_knee_ff - left_hip_ff) + w_action * action[2]
        # right knee joint
        torques[0, 8] = w_ff * (right_knee_ff - right_hip_ff) + w_action * action[3]

        # add compensation torque back so that sim can reflect 
        torques[0, 9] += left_hip_ff
        torques[0, 8] += right_hip_ff

        # joints are mirrored
        torques[0, 6] *= factor
        torques[0, 7] *= -1 * factor
        torques[0, 8] *= factor
        torques[0, 9] *= -1 * factor

        sim.robot_apply_torque(torques)
        #print(sim.robot.get_applied_joint_efforts())

        # get resulting states
        raw_new = sim.get_robot_states()
        sim_angles = raw_new.positions[0, TORQUE_JOINTS] # mock gait data available only for 4 joints
        #sim_vel = raw_new.velocities[0, TORQUE_JOINTS] 

        # subtract upper body compensation torque as we intended, for accurate reward calculation
        torques[0, 8] -= left_hip_ff
        torques[0, 9] -= right_hip_ff

        # compute reward to the current action
        reward = funcs.compute_reward(
            sim_angles, gait_data, torques[0, TORQUE_JOINTS]
        )
        score += reward

        # new state
        new_observation = np.concatenate([
            raw_new.positions[0, JOINTS],
            #raw_new.velocities[0, JOINTS]
        ])

        step += 1
        done = (step >= MAX_STEPS)
        agent.record(observation, action, reward, new_observation, int(done))
        observation = new_observation

        if step % learn_every == 0:
            agent.learn()

        if done:
            # save scores
            score_history.append(score)
            print(f"Episode {episode} | Score: {score:.2f} | Avg: {np.mean(score_history[-25:]):.2f}")
            if episode % 25 == 0:
                agent.save_modules()

##app.close()
# TODO: plot graph