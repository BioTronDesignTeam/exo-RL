import numpy as np
import torch as t

from modules.relay_buffer import RelayBuffer
from modules.ou_action_noise import OUActionNoise
from modules.actor_network import ActorNetwork
from modules.critic_network import CriticNetwork

# tau: target update rate (how fast the network updates)
# gamma: future reward discount (between 0.0 and 1.0)
# learning rates: how fast the network updates their weights during training --> faster LR but unstable, stable but slow LR
# hidden layers: process input with previous learning
class Agent:
    def __init__(self, actor_learning_rate, critic_learning_rate, input_size, 
            tau, env, gamma=0.99, num_actions=2, max_size=1000000, layer1_size=400, layer2_size=300, batch_size=64):
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.relay_buffer = RelayBuffer(max_size, input_size, num_actions)
        self.actor = ActorNetwork(actor_learning_rate, input_size, layer1_size, layer2_size, num_actions, 'Actor')
        self.target_actor = ActorNetwork(actor_learning_rate, input_size, layer1_size, layer2_size, num_actions, 'TargetActor')
        self.critic = CriticNetwork(critic_learning_rate, input_size, layer1_size, layer2_size, num_actions, 'Critic')
        self.target_critic = CriticNetwork(critic_learning_rate, input_size, layer1_size, layer2_size, num_actions, 'TargetCritic')
        self.noise = OUActionNoise(action=np.zeros(num_actions))
        self.update_network_parameters(tau=1)

    def choose_action(self, observation):
        self.actor.eval()
        observation = t.tensor(observation, dtype=t.float).to(self.actor.device)
        action = self.actor(observation).to(self.actor.device)
        action_prime = action + t.tensor(self.noise(), dtype=t.float).to(self.actor.device)
        self.actor.train()
        return action_prime.cpu().detach.numpy()

    def record(self, state, action, reward, next_state, done):
        self.relay_buffer.record(state, action, reward, next_state, done)
    
    def learn(self):
        # only start learning if the buffer has enough experiences
        if self.relay_buffer.counter < self.batch_size:
            return
        
        # sample a batch of experiences
        state, action, reward, next_state, done = self.relay_buffer.sample_buffer(self.batch_size)

        # send the experience to the device (GPU/CPU)
        state = t.tensor(state, dtype=t.float).to(self.critic.device)
        action = t.tensor(action, dtype=t.float).to(self.critic.device)
        next_state = t.tensor(next_state, dtype=t.float).to(self.critic.device)
        reward = t.tensor(reward, dtype=t.float).to(self.critic.device)
        done = t.tensor(done).to(self.critic.device)

        # set networks to evaluation mode
        self.target_actor.eval()
        self.target_critic.eval()
        self.critic.eval()

        target_actions = self.target_actor.forward(next_state)
        next_q_value = self.target_critic.forward(next_state, target_actions)
        q_value = self.critic.forward(state, action)

        # compute the target Q-values using the Bellman equation:
        # target Q = reward + gamma * next_state_Q (if episode not finished)
        target_q_values = []
        for j in range(self.batch_size):
            target_q_values.append(reward[j] + self.gamma * next_q_value[j] * done[j])
        target_q_values = t.tensor(target_q_values).to(self.critic.device)
        target_q_values = target_q_values.view(self.batch_size, 1)

        # train critic network:
        # set network to training mode
        self.critic.train()
        # clear old gradients stored in the critic optimizer
        self.critic.optimizer.zero_grad()
        # compute critic loss (diff between predicted q and target q)
        critic_loss = t.nn.functional.mse_loss(target_q_values, q_value)
        # backpropagate the loss to compute gradients for critic weights
        critic_loss.backward()
        # update critic network weights using the optimizer
        self.critic.optimizer.step()

        # train actor network:
        self.critic.eval()
        self.actor.optimizer.zero_grad()
        action = self.actor.forward(state)
        self.actor.train()

        # compute actor loss
        # add a negative sign because we want to maximize Q-value but optimizers minimize loss
        actor_loss = -self.critic.forward(state, action)
        actor_loss = t.mean(actor_loss) 
        actor_loss.backward()
        self.actor.optimizer.step()

        # update target actor and targete critic network
        self.update_network_parameters()

    def update_network_parameters(self, tau=None):
        if tau is None:
            tau = self.tau

        # get all parameters (weights and biases) from the networks
        actor_params = self.actor.named_parameters()
        critic_params = self.critic.named_parameters()
        target_actor_params = self.target_actor.named_parameters()
        target_critic_params = self.target_critic.named_parameters()

        # convert parameter lists into dictionaries for easier access by name
        actor_state_dict = dict(actor_params)
        critic_state_dict = dict(critic_params)
        target_actor_dict = dict(target_actor_params)
        target_critic_dict = dict(target_critic_params)

        # update target critic parameters:
        # target_param = tau * main_param + (1 - tau) * target_param
        for name in critic_state_dict:
            critic_state_dict[name] = tau * critic_state_dict[name].clone() + (1 - tau) * target_critic_dict[name].clone()
        
        # load the updated parameters into the target critic network
        self.target_critic.load_state_dict(critic_state_dict)

        # update target actor parameters:
        for name in actor_state_dict:
            actor_state_dict[name] = tau * actor_state_dict[name].clone() + (1 - tau) * target_actor_dict[name].clone()
            
        # load the updated parameters into the target actor network
        self.target_actor.load_state_dict(actor_state_dict)

    def save_modules(self):
        self.actor.save_checkpoint()
        self.critic.save_checkpoint()
        self.target_actor.save_checkpoint()
        self.target_critic.save_checkpoint()
    
    def load_modules(self):
        self.actor.load_checkpoint()
        self.critic.load_checkpoint()
        self.target_actor.load_checkpoint()
        self.target_critic.load_checkpoint()