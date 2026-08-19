from qnet import BranchingQNetwork
from deep_q import DeepQ, DEVICE
from fshark import Environment
import torch
import sys

# TODO move this to util
def preprocess(frames):
    t_frames = [torch.tensor(f, dtype=torch.float32, device=DEVICE).swapaxes(0,-1) for f in frames]
    t_greyscale = [torch.mean(t, 0, keepdim=True) for t in t_frames]
    return torch.cat(t_greyscale)

def evaluate(id, mame_path):
    env = Environment(f"env{id}", mame_path)
    env.start()
    agent = DeepQ(BranchingQNetwork, [9, 3], alpha=0.0, gamma=0., epsilon=0.0, c=1000)

    frames, reward, _ = env.step(0,0)

    s = preprocess(frames)

    with torch.no_grad():
        while True:
            actions = agent.take_action(s)
            cpu_actions = actions.detach().cpu()
            frames, reward, _ = env.step(cpu_actions[0].item(), cpu_actions[1].item())
            s = preprocess(frames)

            print(f'Reward: {reward}')



if __name__ == '__main__':
    mame_path = "/Users/zyoussef/code/mame_rl/mame"
    evaluate(0, mame_path)