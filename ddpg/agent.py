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
        self.noise = OUActionNoise(mean=np.zeros(num_actions))
        self.update_network_parameters(tau=1)

    def choose_action(self, observation):
        self.actor.eval()
        observation = t.tensor(observation, dtype=t.float).to(self.actor.device)
        mean = self.actor(observation).to(self.actor.device)
        mean_prime = mean + t.tensor(self.noise(), dtype=t.float).to(self.actor.device)
        self.actor.train()
        return mean_prime.cpu().detach.numpy()

    def record(self, state, action, reward, next_state, done):
        self.relay_buffer.record(state, action, reward, next_state, done)
    
    def learn(self):
        if self.relay_buffer.counter < self.batch_size:
            return
        state, action, reward, next_state, done = self.relay_buffer.sample_buffer(self.batch_size)

        state = t.tensor(state, dtype=t.float).to(self.critic.device)
        action = t.tensor(action, dtype=t.float).to(self.critic.device)
        next_state = t.tensor(next_state, dtype=t.float).to(self.critic.device)
        reward = t.tensor(reward, dtype=t.float).to(self.critic.device)
        done = t.tensor(done).to(self.critic.device)

        self.target_actor.eval()
        self.target_critic.eval()
        self.critic.eval()

        target_actions = self.target_actor.forward(next_state)
        target_critic_value = self.target_critic.forward(next_state, target_actions)
        critic_value = self.critic.forward(state, action)

        target = []
        for j in range(self.batch_size):
            target.append(reward[j] + self.gamma * target_critic_value[j] * done[j])
        target = t.tensor(target).to(self.critic.device)
        target = target.view(self.batch_size, 1)

        self.critic.train()
        self.critic.optimizer.zero_grad()
        critic_loss = t.nn.functional.mse_loss(target, critic_value)
        critic_loss.backward()
        self.critic.optimizer.step()

        self.critic.eval()
        self.actor.optimizer.zero_grad()
        mean = self.actor.forward(state)
        self.actor.train()

        actor_loss = -self.critic.forward(state, mean)
        actor_loss = t.mean(actor_loss) 
        actor_loss.backward()
        self.actor.optimizer.step()

        self.update_network_parameters()

    def update_network_parameters(self, tau=None):
        if tau is None:
            tau = self.tau

        actor_params = self.actor.named_parameters()
        critic_params = self.critic.named_parameters()
        target_actor_params = self.target_actor.named_parameters()
        target_critic_params = self.target_critic.named_parameters()

        actor_state_dict = dict(actor_params)
        critic_state_dict = dict(critic_params)
        target_actor_dict = dict(target_actor_params)
        target_critic_dict = dict(target_critic_params)

        for name in critic_state_dict:
            critic_state_dict[name] = tau * critic_state_dict[name].clone() + (1 - tau) * target_critic_dict[name].clone()
        
        self.target_critic.load_state_dict(critic_state_dict)

        for name in actor_state_dict:
            actor_state_dict[name] = tau * actor_state_dict[name].clone() + (1 - tau) * target_actor_dict[name].clone()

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