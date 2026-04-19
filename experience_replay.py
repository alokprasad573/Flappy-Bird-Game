from collections import deque
import random

class ExperienceReplay:
    def __init__(self, maxlen, seed=None):
        self.memory = deque([], maxlen=maxlen)
        
    def add_sample(self, new_experience):
        self.memory.append(new_experience)
        
    def sample(self, size): # Renamed for consistency
        return random.sample(self.memory, size)
    
    def __len__(self):
        return len(self.memory)