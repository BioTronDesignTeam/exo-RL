import numpy as np
import torch as t
import os

# decides the action to take. suggests action (torque).
class ActorNetwork(t.nn.Module):
    def __init__(self, learning_rate, input_size, fc1_size, fc2_size, num_actions, name, checkpoint_dir='temp/ddpg'):
        super(ActorNetwork, self).__init__()
        self.input_size = input_size
        self.fc1_size = fc1_size
        self.fc2_size = fc2_size
        self.num_actions = num_actions
        self.checkpoint_file = os.path.join(checkpoint_dir, name, "_ddpg")

        # first hidden layer 
        self.fc1 = t.nn.Linear(input_size, fc1_size)
        f1 = 1 / np.sqrt(self.fc1.weight.data.size()[0])
        t.nn.init.uniform_(self.fc1.weight.data, -f1, f1)
        t.nn.init.uniform_(self.fc1.bias.data, -f1, f1)
        self.bn1 = t.nn.LayerNorm(fc1_size)

        # second hidden layer
        self.fc2 = t.nn.Linear(fc1_size, fc2_size)
        f2 = 1 / np.sqrt(self.fc2.weight.data.size()[0])
        t.nn.init.uniform_(self.fc2.weight.data, -f2, f2)
        t.nn.init.uniform_(self.fc2.bias.data, -f2, f2)
        self.bn2 = t.nn.LayerNorm(fc2_size)

        f3 = 0.003
        self.mean = t.nn.Linear(fc2_size, num_actions)
        t.nn.init.uniform_(self.mean.weight.data, -f3, f3)
        t.nn.init.uniform_(self.mean.bias.data, -f3, f3)

        self.optimizer = t.optim.Adam(self.parameters(), lr=learning_rate)
        self.device = t.device('cuda:0' if t.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, state):
        x = self.fc1(state)
        x = self.bn1(x)
        x = t.nn.functional.relu(x)
        x = self.fc2(x)
        x = self.bn2(x)
        x = t.nn.functional.relu(x)
        x = t.tanh(self.mean(x))

    def save_checkpoint(self):
        print('... saving checkpoint ...')
        t.save(self.state_dict(), self.checkpoint_file)

    def load_checkpoint(self):
        print('... loading checkpoint ...')
        self.load_state_dict(t.load(self.checkpoint_file))