import numpy as np
import asyncio
from omni.isaac.kit import SimulationApp

from data.data import MockData
from ddpg.agent import Agent
from sim.sim import Sim
import utils.utils as utils

# run script with: isaacsim --headless main.py
app = SimulationApp({'headless': False})

# process mock data
data = MockData()
gait_trajectory = data.get_trajectory(subject_id=1)

sim = Sim() 
asyncio.run(sim.setup_scene())

# input size: 10
# number of output: 4
agent = Agent(actor_learning_rate=1e-4, critic_learning_rate=1e-3, 
    input_size=[10], tau=0.001, batch_size=64, layer1_size=400, layer2_size=300, num_actions=4)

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

score_history = []
i = 0
for gait_data in gait_trajectory:
    left_knee_angle = gait_data[0]
    left_hip_angle = gait_data[1]
    right_knee_angle = gait_data[2]
    right_hip_angle = gait_data[3]

    left_hip_ff = utils.ff_torque(left_hip_angle, len_thigh_com, mass_thigh)
    left_knee_ff = utils.ff_torque(left_knee_angle, len_shank_com, mass_shank)
    right_hip_ff = utils.ff_torque(right_hip_angle, len_thigh_com, mass_thigh)
    right_knee_ff = utils.ff_torque(right_knee_angle, len_shank_com, mass_shank)

    done = False
    score = 0
    observation = sim.reset()
    while not done:
        action = agent.choose_action(observation)

        # initially subtracts hip torque from knee torque to prevent over-assistance
        fused_torques = [
            w_ff * (left_knee_ff - left_hip_ff) + w_action * action[0], 
            w_ff * left_hip_ff + w_action * action[1],
            w_ff * (right_knee_ff - right_hip_ff) + w_action * action[2],
            w_ff * right_hip_ff + w_action * action[3]
        ]

        # add upper body compensation torque back so sim reflects states more realisticlally
        fused_torques[0] += left_hip_ff
        fused_torques[2] += right_hip_ff
        sim.robot_apply_torque(fused_torques)

        new_state = sim.get_robot_states()
        sim_angles = new_state.positions
        sim_vel = new_state.velocities
        #use effors?

        # calculate angular velocity from mock gait data.
        # in the future, we will use real IMUs data
        actual_vel = np.diff(gait_data, axis=0) / 0.01 # assume 100 hz step time
        # subtract upper body compansation torque as it was initially
        fused_torques[0] -= left_hip_ff
        fused_torques[2] -= right_hip_ff

        # compute reward
        reward = utils.compute_reward(sim_angles, gait_data, sim_vel, actual_vel, fused_torques)
        agent.record(observation, action, reward, new_state, int(done))
        agent.learn()
        score += reward
        observation = new_state
    
    score_history.append(score)
    i += 1
    if i % 25 == 0:
        agent.save_modules()

# TODO: plot graph