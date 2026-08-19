import torch
from torch_sampling import choice

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class PrioritizedReplay:
    def __init__(self, max_len=10000):
        self.states = None
        self.actions = None
        self.rewards = None
        self.nexts = None
        self.terminations = None
        self.errors = None

        self.empty = True
        self.max_len = max_len

        self.add_list_dim = lambda t: t.reshape((1,) + t.shape)

    def add(self, s, a, r, sp, term, e):
        if self.empty:
            self.states = self.add_list_dim(s)
            self.actions = self.add_list_dim(a)
            self.rewards = self.add_list_dim(r)
            self.nexts = self.add_list_dim(sp)
            self.errors = self.add_list_dim(e)
            self.terminations = self.add_list_dim(term)
            self.empty = False
        else:
            if self.states.shape[0] >= self.max_len:
                self.states = self.states[1:]
                self.actions = self.actions[1:]
                self.rewards = self.rewards[1:]
                self.nexts = self.nexts[1:]
                self.terminations = self.terminations[1:]
                self.errors = self.errors[1:]
            self.states = torch.cat((self.states, self.add_list_dim(s)))
            self.actions = torch.cat((self.actions, self.add_list_dim(a)))
            self.rewards = torch.cat((self.rewards, self.add_list_dim(r)))
            self.nexts = torch.cat((self.nexts, self.add_list_dim(sp)))
            self.terminations = torch.cat((self.terminations, self.add_list_dim(term)))
            self.errors = torch.cat((self.errors, self.add_list_dim(e)))

    def sample(self, k=32):
        if self.empty:
            raise Exception("Attempt to sample empty replay")

        n = self.states.shape[0]

        idx = choice(torch.arange(n, dtype=torch.int, device=DEVICE), min(k,n), False, self.errors)

        return(self.states[idx], self.actions[idx], self.rewards[idx], self.nexts[idx], self.terminations[idx], idx)

    def update(self, idx, errors):
        self.errors[idx] = errors