from enum import Enum
from MAMEToolkit.emulator import Emulator, Action
from MAMEToolkit.emulator import Address, list_actions
import numpy as np

class Actions(Enum):
    COIN_P1 =   Action(':VBLANK', 'Coin 1')
    P1_START =  Action(':VBLANK', '1 Player Start')

    P1_UP =     Action(':P1', 'P1 Up')
    P1_DOWN =   Action(':P1', 'P1 Down')
    P1_LEFT =   Action(':P1', 'P1 Left')
    P1_RIGHT =  Action(':P1', 'P1 Right')

    P1_SHOOT = Action(':P1', 'P1 Button 1')
    P1_BOMB = Action(':P1', 'P1 Button 2')

def index_to_move(index):
    return {
        0: [],
        1: [Actions.P1_UP],
        2: [Actions.P1_DOWN],
        3: [Actions.P1_LEFT],
        4: [Actions.P1_RIGHT],
        5: [Actions.P1_UP, Actions.P1_LEFT],
        6: [Actions.P1_DOWN, Actions.P1_RIGHT],
        7: [Actions.P1_LEFT, Actions.P1_DOWN],
        8: [Actions.P1_RIGHT, Actions.P1_UP],
    }[index]

def index_to_action(index):
    return {
        0: [],
        1: [Actions.P1_SHOOT],
        2: [Actions.P1_BOMB],
    }[index]

def setup_memory_addresses():
    return {
        'lives' : Address('0x030429', 'u8'),
        'credits': Address('0x0302F9', 'u8'),
        'score': Address('0x030420', 'u32')
        #TODO: Need to find memory storing game state
        # - When main menu has loaded
        # - When game has been started
        # - When game is loading after life loss
        # - When game is over
        # - When game is in the high score screen
    }

def reward(score_change, life_change):
    # TODO: Penalty for bombing without bomb?
    if life_change < 0:
        return -10
    elif score_change != 0:
        return abs(score_change)
    else:
        return 0.01

def process_frame(frame):
    # TODO
    return frame

class Environment(object):
    def __init__(self, env_id, mame_root, frame_ratio=3, frames_per_step=3, render=True, throttle=False, frame_skip=0, sound=False, debug=False):
        self.frame_ratio = frame_ratio
        self.frames_per_step = frames_per_step
        self.throttle = throttle
        self.emu = Emulator(env_id, mame_root, "fshark", setup_memory_addresses(), frame_ratio=frame_ratio, render=render, throttle=throttle, frame_skip=frame_skip, sound=sound, debug=debug)
        print('Emulator Connected')
        self.started = False

        self.lives = -1
        self.score = -1

    def episode_start(self):
        data = self.emu.step([Actions.COIN_P1.value])
        while data['credits'] == 0:
            data = self.emu.step([Actions.COIN_P1.value])
        # TODO: This isn't working?
        for _ in range(10):
            data = self.emu.step([Actions.P1_START.value])
            data = self.emu.step([])
        while data['score'] != 0:
            data = self.emu.step([Actions.P1_START.value])
        print('Starting Episode')
        self.lives = data['lives']
        self.score = data['score']

    def start(self):
        if self.throttle:
            for _ in range(250 // self.frame_ratio):
                self.emu.step([])
        self.episode_start()
        self.started = True

    def step(self, movement, action):
        inputs = [action.value for action in (index_to_move(movement) + index_to_action(action))]
        r = 0
        frames = []
        for _ in range(self.frames_per_step):
            data = self.emu.step(inputs)
            r += reward(data['score'] - self.score, data['lives'] - self.lives)
            self.score = data['score']
            self.lives = data['lives']
            frames.append(process_frame(data['frame']))
            # TODO skip load back to gameplay between lives
        # TODO: this currently skips the last life
        terminated = self.lives == 0
        if terminated:
            self.episode_start()

        return frames, r, terminated

if __name__ == '__main__':
    #print(list_actions('./mame', 'fshark'))
    env = Environment('test', './mame')
    env.start()
    while True:
        env.step(np.random.randint(0, 8), np.random.randint(0, 2))
