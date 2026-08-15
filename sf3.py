from MAMEToolkit.sf_environment import Environment
from qnet import BranchingQNetwork
from deep_q import DeepQ
import torch

def preprocess(frames):
    t_frames = [torch.tensor(f, dtype=torch.float32).swapaxes(0,-1) for f in frames]
    t_greyscale = [torch.mean(t, 0, keepdim=True) for t in t_frames]
    return torch.cat(t_greyscale)

def run_env(id, mame_path):
    env = Environment(f"env{id}", mame_path)
    env.start()
    
    agent = DeepQ(BranchingQNetwork, [9, 10], alpha=0.05, gamma=0.9, epsilon=0.3, c=1000)

    frames, reward, round_done, stage_done, game_done = env.step(0, 0)

    s = preprocess(frames)
    i = 0

    while True:
        actions = agent.take_action(s)
        frames, reward, round_done, stage_done, game_done = env.step(actions[0].item(), actions[1].item())
        s_prime = preprocess(frames)

        if s_prime.shape[0] != 3:
            continue

        r = torch.tensor(reward['P1'], dtype=torch.float32)
        agent.update(s, actions, r, s_prime)

        s = s_prime

        i += 1
        if i % 1000 == 0:
            agent.save_weights(f"models/checkpoint_{i}.pth")

        if game_done:
            env.new_game()
        elif stage_done:
            env.next_stage()
        elif round_done:
            env.next_round()

if __name__ == '__main__':
    mame_path = "/Users/zyoussef/code/mame_rl/mame"
    run_env(0, mame_path)