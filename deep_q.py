import torch
import numpy as np
from replay import PrioritizedReplay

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
            return torch.tensor([np.random.randint(0, a - 1) for a in self.action_shape], dtype=torch.int)
        else:
            return torch.argmax(self.action_network(s), dim=1)

    def calc_error(self, s, a, r, sprime):
        # Run necessary forward passes
        qprime = self.action_network(sprime)
        a_target = torch.argmax(qprime, dim=1)
        qtarget = self.target_network(sprime)

        # Compute TD Target
        target = torch.stack([qtarget[i, a_target[i]] for i in range(qprime.shape[0])])
        target = r + self.gamma * torch.mean(target)

        # Get current Q(s,a) value
        current = self.action_network(s)
        current = torch.stack([current[i, a[i]] for i in range(current.shape[0])])
        current = torch.mean(current)

        # Compute and return square TD error
        loss = target.detach() - current
        error = loss * loss
        return error

    def update(self, s, a, r, sprime):
        # Compute TD loss for new sample,
        # then insert into replay
        self.replay.add(s, a, r, sprime, self.calc_error(s, a, r,  sprime))

        # Sample replay
        states, actions, rewards, nexts, idx = self.replay.sample()

        # Compute MSE from replay samples
        errors = torch.stack([self.calc_error(s, a, r, sprime) for (s, a, r, sprime) in zip(states, actions, rewards, nexts)])
        mse = torch.mean(errors)

        # Update network
        self.optim.zero_grad()
        mse.backward()
        self.optim.step()

        # Update replay weights
        self.replay.update(idx, errors)

        # Sync target
        self.sync_counter += 1
        if self.sync_counter % self.c == 0:
            self.sync_target()

    def save_weights(self, filepath):
        torch.save(self.action_network.state_dict(), filepath)