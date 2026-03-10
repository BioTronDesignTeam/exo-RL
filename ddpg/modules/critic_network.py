import numpy as np
import torch as t
import os

# critic network evaluates the quality of a given state-action pair.
# it tells how good an action is.
class CriticNetwork(t.nn.Module):
    # a neural network consists of 3 types of layers:
    # input layer --> hidden layer(s) --> output layer
    def __init__(self, learning_rate, input_size, fc1_size, fc2_size, num_actions, name, checkpoint_dir='temp/ddpg'):
        super(CriticNetwork, self).__init__()
        self.input_size = input_size
        self.fc1_size = fc1_size
        self.fc2_size = fc2_size
        self.num_actions = num_actions
        self.checkpoint_file = os.path.join(checkpoint_dir, name, "_ddpg")

        # Creates the first fully connected (FC) layer or idden layer
        self.fc1 = t.nn.Linear(input_size, fc1_size)
        # Pytorch's Linear layer creates weights and bias by default.
        # But we re-initialize them in our way to ensure they are roughly in a reasonable range for stable training.
        # a scailing factor used to initialize weight and bias
        f1 = 1 / np.sqrt(input_size)
        # randomly initializes weights within the range of [-f1, f1]
        t.nn.init.uniform_(self.fc1.weight.data, -f1, f1)
        # randomly initializes bias within the range of [-f1, f1]
        t.nn.init.uniform_(self.fc1.bias.data, -f1, f1)
        # creates a layernorm function later used to normalize outputs of FC1 during the forward pass.
        # normalizing outputs helps stabilize training and prevents them from being too large or too small,
        self.bn1 = t.nn.LayerNorm(fc1_size)

        # Creates the second hidden layer
        self.fc2 = t.nn.Linear(fc1_size, fc2_size)
        f2 = 1 / np.sqrt(self.fc2.weight.data.size()[0])
        t.nn.init.uniform_(self.fc2.bias.data, -f2, f2)
        self.bn2 = t.nn.LayerNorm(fc2_size)

        # Creates the output layer
        self.action_value = t.nn.Linear(num_actions, fc2_size)
        f3 = 0.003
        self.q = t.nn.Linear(fc2_size, 1)
        t.nn.init.uniform_(self.q.weight.data, -f3, f3)
        t.nn.init.uniform_(self.q.bias.data, -f3, f3)

        # updates the network's weights and bias during training
        # new weight = old weight - gradient * learning rate (plus some adaptive adjustments)
        # gradient is the direction toward reducing the predicted error (== predictd Q-value - target Q-value)
        # the target Q-value is calculated using the Bellman equation.
        # learning rate controls the size of each step. Adam 
        self.optimizer = t.optim.Adam(self.parameters(), lr=learning_rate)

        # select where to run the policy on cpu or gpu.
        # since this is expensive algorithm run this on GPU. CPU is not recommended.
        self.device = t.device('cuda:0' if t.cuda.is_available() else 'cpu')
        
        self.to(self.device)

    # computes the Q-value (quality) for a given state-action pair.
    # a higher Q-value means the action is expected to be better (leads to higher future reward).
    # a lower Q-value means the action is expected to be worse (leads to lower future reward).
    def forward(self, state, action):
        # process state (raw input) through fc1
        state_value = self.fc1(state)
        # normalize outputs
        state_value = self.bn1(state_value)
        # Rectified Linear Unit (ReLU): set all negative values to zero. Leave only positive values unchanged.
        # setting them to zero introduces non-linearity to learning, allowing the network to learn complex patterns.
        # ReLU is just a simple way to add non-linearity to the network
        state_value = t.nn.functional.relu(state_value)
        # process the fc1 outputs through fc2
        state_value = self.fc2(state_value)
        # normalize outputs
        state_value = self.bn2(state_value)

        # process the action input through its own layer and apply ReLU.
        action_value = t.nn.functional.relu(self.action_value(action))
        # combine the processed state and action features. Then apply ReLU to introduce non-linearity.
        q_value = t.nn.functional.relu(t.add(state_value, action_value))
        # pass the combined features to the final layer, producing Q-value for this action.
        q_value = self.q(q_value)

        return q_value 

    def save_checkpoint(self):
        print('... saving checkpoint ...')
        t.save(self.state_dict(), self.checkpoint_file)

    def load_checkpoint(self):
        print('... loading checkpoint ...')
        self.load_state_dict(t.load(self.checkpoint_file))