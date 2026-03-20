import numpy as np

from data.data import MockData
from ddpg.agent import Agent
import funcs.funcs as funcs
from sim.sim import Sim, app


# launch a script with isaacsim using isim.bat: ex) isim.bat main.py

# process mock data
data = MockData()
gait_trajectory = data.get_trajectory(subject_id=1)

sim = Sim() 
sim.setup_scene()

# input size: 8 joint positions + 8 joint velocities
# number of output (action): 2 torque output for motors on hip joints
# joints info:
# ['Left_HChassie_Joint', 'Righ_HChassie_Joint',  --> chassie joint isnt used
#  'Left_Hip_Shaft_Joint', 'Right_Hip_Shaft_Joint', 
#  'Left_Hip_Cycloidal_Joint', 'Right_Hip_Cycloidal_Joint', 
#  'Left_UpperLegs_Joint', 'Right_UpperLeggs_Joint', 
#  'Left_LowerLegs_Joint', 'Right_LowerLegs_Joint']

agent = Agent(actor_learning_rate=1e-4, critic_learning_rate=1e-3, 
    input_size=16, tau=0.001, batch_size=64, layer1_size=400, layer2_size=300, num_actions=4)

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
TORQUE_JOINTS = [4, 5, 8, 9] # output torque for cyclodial and lower leg joints

score_history = []
episode = 0
step = 0
score = 0
done = True
gait_iter = iter(gait_trajectory)
gait_data = None
observation = None
prev_angles = None

left_hip_ff = 0
left_knee_ff = 0
right_hip_ff = 0
right_knee_ff = 0

sim.reset(reset_robot=False)

while app.is_running():
    app.update()

    # pin exo at air every frame 
    sim.robot.set_world_poses(
        positions=np.array([[0, 0, 1]]), 
        orientations=np.array([[1, 0, 0 ,0]])
    )
    sim.robot.set_velocities(np.zeros((1, 6)))

    if done:
        # get new gait data
        gait_data = next(gait_iter, None)
        if gait_data is None:
            gait_iter = iter(gait_trajectory)  # loop infinitely
            gait_data = next(gait_iter)
        
        print("gait_data: ", gait_data)

        # fetch current gait data 
        left_knee_angle  = gait_data[0]
        left_hip_angle   = gait_data[1]
        right_knee_angle = gait_data[2]
        right_hip_angle  = gait_data[3]

        # compute feedforward torque
        left_hip_ff   = funcs.ff_torque(left_hip_angle,   len_thigh_com, mass_thigh)
        left_knee_ff  = funcs.ff_torque(left_knee_angle,  len_shank_com, mass_shank)
        right_hip_ff  = funcs.ff_torque(right_hip_angle,  len_thigh_com, mass_thigh)
        right_knee_ff = funcs.ff_torque(right_knee_angle, len_shank_com, mass_shank)

        # get current states (observation)
        raw_state = sim.get_robot_states()
        observation = np.concatenate([
            raw_state.positions[0,  JOINTS],
            raw_state.velocities[0, JOINTS]
        ])
        prev_angles = raw_state.positions[0, TORQUE_JOINTS].copy()

        score = 0
        step  = 0
        done  = False
        episode += 1
    else:
        # get assistive torque to the current state
        action = agent.choose_action(observation)

        # calculate assistive torque on our way
        torques = np.zeros(sim.robot.num_dof)
        # left hip joint
        torques[4] = w_ff * left_hip_ff + w_action * action[0]
        # right knee joint
        torques[5] = w_ff * right_hip_ff + w_action * action[1]
        # left knee joint
        torques[8] = w_ff * (left_knee_ff - left_hip_ff) + w_action * action[2]
        # right knee joint
        torques[9] = w_ff * (right_knee_ff - right_hip_ff) + w_action * action[3]

        # add compensation torque back so that sim can reflect 
        torques[8] += left_hip_ff
        torques[9] += right_hip_ff

        sim.robot_apply_torque(torques)

        # get resulting states
        raw_new   = sim.get_robot_states()
        sim_angles = raw_new.positions[0,  TORQUE_JOINTS]   
        sim_vel    = raw_new.velocities[0, TORQUE_JOINTS] 

        # calculate velocity. this will be removed once we test with real exo
        actual_vel  = (sim_angles - prev_angles) / 0.01
        prev_angles = sim_angles.copy()

        # subtract upper body compensation torque as we intended (to avoid over assist)
        torques[8] -= left_hip_ff
        torques[9] -= right_hip_ff

        # compute reward to the current action
        reward = funcs.compute_reward(
            sim_angles, gait_data,
            sim_vel, actual_vel, torques[TORQUE_JOINTS]
        )

        # new state
        new_observation = np.concatenate([
            raw_new.positions[0, JOINTS],
            raw_new.velocities[0, JOINTS]
        ])

        step += 1
        done  = (step >= MAX_STEPS)
        agent.record(observation, action, reward, new_observation, int(done))
        agent.learn()

        score += reward
        observation = new_observation

        if done:
            # save scores
            score_history.append(score)
            print(f"Episode {episode} | Score: {score:.2f} | Avg: {np.mean(score_history[-25:]):.2f}")
            if episode % 25 == 0:
                agent.save_modules()

##app.close()
# TODO: plot graph