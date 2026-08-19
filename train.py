from qnet import BranchingQNetwork
from deep_q import DeepQ, DEVICE
from fshark import Environment
import torch
import cProfile

PROFILING = False

def preprocess(frames):
    t_frames = [torch.tensor(f, dtype=torch.float32, device=DEVICE).swapaxes(0,-1) for f in frames]
    t_greyscale = [torch.mean(t, 0, keepdim=True) for t in t_frames]
    return torch.cat(t_greyscale)

def run_env(id, mame_path):
    env = Environment(f"env{id}", mame_path)
    env.start()
    
    agent = DeepQ(BranchingQNetwork, [9, 3], alpha=0.05, gamma=0.99, epsilon=0.1, c=1000)

    frames, reward, _ = env.step(0, 0)

    s = preprocess(frames)
    i = 0

    while True:
        actions = agent.take_action(s)
        cpu_actions = actions.detach().cpu()
        frames, reward, terminated = env.step(cpu_actions[0].item(), cpu_actions[1].item())
        s_prime = preprocess(frames)

        print(f'Reward: {reward}')

        r = torch.tensor(reward, dtype=torch.float32, device=DEVICE)
        agent.update(s, actions, r, s_prime, torch.tensor(0.0 if terminated else 1.0, device=DEVICE))

        s = s_prime

        i += 1
        if i % 1000 == 0:
            agent.save_weights(f"models/deepq_fshark_checkpoint_{i}.pth")

        # Terminating early for profiling purposes
        if PROFILING and i >= 100:
            break

if __name__ == '__main__':
    mame_path = "/Users/zyoussef/code/mame_rl/mame"
    if PROFILING:
        cProfile.run('run_env(0, mame_path)')
    else:
        run_env(0,mame_path)
