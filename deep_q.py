import torch
import numpy as np
from replay import PrioritizedReplay

DISABLE_REPLAY = False

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Returns all q[i, a[i]] if q & a are 2 dimensional,
# or all q[i, j, a[i, j]] if all q & a are 3 dimensional
def q_a(q, a):
    x = q[...,a].diagonal(dim1=0, dim2=1)
    if len(x.shape) > 2:
        x = x.diagonal(dim1=1, dim2=2)
    return x

class DeepQ:
    def __init__(self, network, action_shape, alpha, gamma, epsilon, c):
        self.action_network = network(action_shape[0], action_shape[1])
        self.target_network = network(action_shape[0], action_shape[1])
        self.sync_target()
        self.optim = torch.optim.Adam(self.action_network.parameters(), lr = alpha)

        self.gamma = gamma
        self.epsilon = epsilon
        self.c = c
        self.action_shape = action_shape

        self.replay = PrioritizedReplay()
        self.sync_counter = 0

    def sync_target(self):
        self.target_network.load_state_dict(self.action_network.state_dict())

    def take_action(self, s):
        if np.random.rand() < self.epsilon:
            return torch.tensor([np.random.randint(0, a - 1) for a in self.action_shape], dtype=torch.int, device=DEVICE)
        else:
            return torch.argmax(self.action_network(s), dim=1)


    def calc_error(self, s, a, r, sprime, terminated):
        # Run necessary forward passes
        qprime = self.action_network(sprime)
        a_target = torch.argmax(qprime, dim=-1)
        qtarget = self.target_network(sprime)

        # Compute TD Target
        target = q_a(qtarget, a_target)
        target = r + (terminated * self.gamma * torch.mean(target, dim=0))

        # Get current Q(s,a) value
        current = self.action_network(s)
        current = q_a(current, a)
        current = torch.mean(current, dim=0)

        # Compute and return square TD error
        loss = target.detach() - current
        error = loss * loss
        return error

    def update(self, s, a, r, sprime, terminated):
        if DISABLE_REPLAY:
            mse = self.calc_error(s, a, r, sprime, terminated)
        else:
            # Compute TD loss for new sample,
            # then insert into replay
            self.replay.add(s, a, r, sprime, terminated, self.calc_error(s, a, r, sprime, terminated))

            # Sample replay
            states, actions, rewards, nexts, terminations, idx = self.replay.sample()

            # Compute MSE from replay samples
            errors = self.calc_error(states, actions, rewards, nexts, terminations)
            mse = torch.mean(errors)

            # Update replay weights
            self.replay.update(idx, errors)

        # Update network
        self.optim.zero_grad()
        mse.backward()
        self.optim.step()

        # Sync target
        self.sync_counter += 1
        if self.sync_counter % self.c == 0:
            self.sync_target()

    def save_weights(self, filepath):
        torch.save(self.action_network.state_dict(), filepath)