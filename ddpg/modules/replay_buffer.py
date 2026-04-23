import numpy as np

# stores past experience for training the agent
class ReplayBuffer:
    def __init__(self, max_size, input_size, num_actions):
        self.max_size = max_size
        self.counter = 0 # number of times record() was called
        # initialize all buffers to zero
        self.state_buffer = np.zeros((self.max_size, input_size))
        self.new_state_buffer = np.zeros((self.max_size, input_size))
        self.action_buffer = np.zeros((self.max_size, num_actions))
        self.reward_buffer = np.zeros(self.max_size)
        self.terminal_buffer = np.zeros(self.max_size, dtype=np.float32)
    
    def record(self, state, action, reward, new_state, done):
        # add a new experience to the buffer
        # if buffer is full, overwrite old experiences in a circular manner 
        index = self.counter % self.max_size
        self.state_buffer[index] = state
        self.action_buffer[index] = action
        self.reward_buffer[index] = reward
        self.new_state_buffer[index] = new_state
        self.terminal_buffer[index] = 1 - done
        self.counter += 1

    # randomly sample a batch of experiences for training
    def sample_buffer(self, batch_size):
        assert self.counter >= batch_size
        max_size = min(self.counter, self.max_size)
        batch = np.random.choice(max_size, batch_size)
        states = self.state_buffer[batch]
        new_state = self.new_state_buffer[batch]
        reward = self.reward_buffer[batch]
        actions = self.action_buffer[batch]
        terminal = self.terminal_buffer[batch]
        return states, actions, reward, new_state, terminal