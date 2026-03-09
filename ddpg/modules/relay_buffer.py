import numpy as np

# stores past experience used for training
class RelayBuffer:
    def __init__(self, max_size, input_shape, num_actions):
        self.max_size = max_size
        self.counter = 0 # number of times record() was called
        self.state_buffer = np.zeros((self.max_size, *input_shape))
        self.next_state_buffer = np.zeros((self.max_size, *input_shape))
        self.action_buffer = np.zeros((self.max_size, num_actions))
        self.reward_buffer = np.zeros(self.max_size)
        self.terminal_buffer = np.zeros(self.max_size, dtype=np.float32)
    
    def record(self, state, action, reward, next_state, done):
        # set index to zero if buffer size exceeds its capacity.
        # start again to overwrite old records, like circular buffer.
        index = self.counter % self.max_size
        self.state_buffer[index] = state
        self.action_buffer[index] = action
        self.reward_buffer[index] = reward
        self.next_state_buffer[index] = next_state
        self.terminal_buffer[index] = 1 - done
        self.counter += 1

    def sample_buffer(self, batch_size):
        max_size = min(self.counter, batch_size)
        batch = np.random.choice(max_size, batch_size)
        states = self.state_buffer[batch]
        next_states = self.next_state_buffer[batch]
        reward = self.reward_buffer[batch]
        actions = self.action_buffer[batch]
        terminal = self.terminal_buffer[batch]
        return states, actions, reward, next_states, terminal