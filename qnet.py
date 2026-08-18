import torch
import torch.nn as nn
import torch.nn.functional as F
from GaborNet import GaborConv2d

class BranchingQNetwork(nn.Module):
    def __init__(self, n_move, n_act):
        super(BranchingQNetwork, self).__init__()
        self.move_recip = 1.0 / n_move
        self.act_recip = 1.0 / n_act

        # Convolution stack
        self.conv1 = GaborConv2d(3, 32, 8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, 4, 2)
        self.conv3 = nn.Conv2d(64, 64, 3, 1)

        # TODO make this computed from screen width/height
        # passed as arguments
        #self.conv_out = 67584
        self.conv_out = 59904

        # Value MLP
        self.fc1_v = nn.Linear(self.conv_out, 512)
        self.fc2_v = nn.Linear(512, 1)

        # Movement Advantage
        self.fc1_a_move = nn.Linear(self.conv_out, 512)
        self.fc2_a_move = nn.Linear(512, n_move)

        # Action Advantage
        self.fc1_a_act = nn.Linear(self.conv_out, 512)
        self.fc2_a_act = nn.Linear(512, n_act)

        # Nonlinearity
        self.rectify = nn.ReLU()

        # Scale gradients
        scale_grad = lambda grad: grad * 0.25
        for params in [self.fc1_a_act.parameters(), 
                       self.fc1_a_move.parameters(), 
                       self.fc1_v.parameters()]:
            for p in params:
                p.register_hook(scale_grad)

    def forward(self, x):
        # Convolution stack
        x = self.rectify(self.conv1(x))
        x = self.rectify(self.conv2(x))
        x = self.rectify(self.conv3(x))

        x = x.view(-1, self.conv_out)

        # Value MLP
        v = self.rectify(self.fc1_v(x))
        v = self.fc2_v(v)

        # Movement MLP
        a_move = self.rectify(self.fc1_a_move(x))
        a_move = self.fc2_a_move(a_move)

        # Action MLP
        a_act = self.rectify(self.fc1_a_act(x))
        a_act = self.fc2_a_act(a_act)

        # Compute Q Values
        q_move = v + (a_move - self.move_recip * torch.sum(a_move))
        q_act = v + (a_act - self.act_recip * torch.sum(a_act))

        # Pad to same length
        n = max(q_move.shape[1], q_act.shape[1])
        q_move = F.pad(q_move, (0, n - q_move.shape[1]), value=-1e12)
        q_act = F.pad(q_act, (0, n - q_act.shape[1]), value=-1e12)

        return torch.cat((q_move, q_act))