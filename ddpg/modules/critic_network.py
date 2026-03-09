import numpy as np
import torch as t
import os

# evaluates how good an action is
class CriticNetwork(t.nn.Module):
    # neural network has 3 type of layers:
    # input layer --> hidden layer(s) --> output layer
    def __init__(self, learning_rate, input_size, fc1_size, fc2_size, num_actions, name, checkpoint_dir='temp/ddpg'):
        super(CriticNetwork, self).__init__()
        self.input_size = input_size
        self.fc1_size = fc1_size
        self.fc2_size = fc2_size
        self.num_actions = num_actions
        self.checkpoint_file = os.path.join(checkpoint_dir, name, "_ddpg")

        # first fully connected (FC) layer (hidden)
        self.fc1 = t.nn.Linear(input_size, fc1_size)
        f1 = 1 / np.sqrt(self.fc1.weight.data.size()[0])
        t.nn.init.uniform_(self.fc1.weight.data, -f1, f1)
        t.nn.init.uniform_(self.fc1.bias.data, -f1, f1)
        # normalize batch
        self.bn1 = t.nn.LayerNorm(fc1_size)

        # second hidden layer
        self.fc2 = t.nn.Linear(fc1_size, fc2_size)
        f2 = 1 / np.sqrt(self.fc2.weight.data.size()[0])
        t.nn.init.uniform_(self.fc2.bias.data, -f2, f2)
        self.bn2 = t.nn.LayerNorm(fc2_size)

        # output layer
        self.action_value = t.nn.Linear(num_actions, fc2_size)
        f3 = 0.003
        self.q = t.nn.Linear(fc2_size, 1)
        t.nn.init.uniform_(self.q.weight.data, -f3, f3)
        t.nn.init.uniform_(self.q.bias.data, -f3, f3)

        self.optimizer = t.optim.Adam(self.parameters(), lr=learning_rate)
        # since this is expensive algorithm run this on GPU. CPU is not recommended.
        self.device = t.device('cuda:0' if t.cuda.is_available() else 'cpu')
        
        self.to(self.device)

    # process state and action to compute output Q (quality).
    # if Q is positive, it means the action was good. 
    # if Q is negative, it means the action was bad. 
    def forward(self, state, action):
        # process state through 2 hidden layers (FCs) 
        state_value = self.fc1(state)
        state_value = self.bn1(state_value)
        state_value = t.nn.functional.relu(state_value)
        state_value = self.fc2(state_value)
        state_value = self.bn2(state_value)

        # process action through its own layer
        action_value = t.nn.functional.relu(self.action_value(action))
        state_action_value = t.nn.functional.relu(t.add(state_value, action_value))
        state_action_value = self.q(state_action_value)

        return state_action_value

    def save_checkpoint(self):
        print('... saving checkpoint ...')
        t.save(self.state_dict(), self.checkpoint_file)

    def load_checkpoint(self):
        print('... loading checkpoint ...')
        self.load_state_dict(t.load(self.checkpoint_file))