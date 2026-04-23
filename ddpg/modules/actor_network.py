import numpy as np
import torch as t
import os

# action network decides which action to take for a given state
# in our exoskeleton, the action corresponds to the torque to apply at each joint.
# action = [left_knee_torque, left_hip_torque, right_knee_torque, right_hip_torque]
# this output order is configured in Isaac Sim.
class ActorNetwork(t.nn.Module):
    def __init__(self, learning_rate, input_size, fc1_size, fc2_size, num_actions, name, checkpoint_dir='temp/ddpg'):
        super(ActorNetwork, self).__init__()
        self.input_size = input_size
        self.fc1_size = fc1_size
        self.fc2_size = fc2_size
        self.num_actions = num_actions
        self.checkpoint_file = os.path.join(checkpoint_dir, name + "_ddpg")

        # creates first hidden layer 
        self.fc1 = t.nn.Linear(input_size, fc1_size)
        f1 = 1 / np.sqrt(self.fc1.weight.data.size()[1])
        t.nn.init.uniform_(self.fc1.weight.data, -f1, f1)
        t.nn.init.uniform_(self.fc1.bias.data, -f1, f1)
        self.bn1 = t.nn.LayerNorm(fc1_size)

        # creates second hidden layer
        self.fc2 = t.nn.Linear(fc1_size, fc2_size)
        f2 = 1 / np.sqrt(self.fc2.weight.data.size()[1])
        t.nn.init.uniform_(self.fc2.weight.data, -f2, f2)
        t.nn.init.uniform_(self.fc2.bias.data, -f2, f2)
        self.bn2 = t.nn.LayerNorm(fc2_size)

        # creates output layer
        f3 = 0.003
        self.mu = t.nn.Linear(fc2_size, num_actions)
        t.nn.init.uniform_(self.mu.weight.data, -f3, f3)
        t.nn.init.uniform_(self.mu.bias.data, -f3, f3)

        self.optimizer = t.optim.Adam(self.parameters(), lr=learning_rate)
        self.device = t.device('cuda' if t.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, state):
        # first hidden layer
        x = self.fc1(state)
        x = self.bn1(x)
        x = t.nn.functional.relu(x)
        # second hidden layer
        x = self.fc2(x)
        x = self.bn2(x)
        x = t.nn.functional.relu(x)
        # scales the output in [-1, 1] using tanh, limiting the final torque
        x = t.tanh(self.mu(x))
        return x

    def save_checkpoint(self):
        print('... saving checkpoint ...')
        os.makedirs(os.path.dirname(self.checkpoint_file), exist_ok=True)
        t.save(self.state_dict(), self.checkpoint_file)

    def load_checkpoint(self):
        print('... loading checkpoint ...')
        self.load_state_dict(t.load(self.checkpoint_file, map_location=self.device))