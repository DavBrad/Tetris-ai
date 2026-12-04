# DQN Clears Train 2 is an experimental modification meant to use a 200 input model on all 40 potential board layouts, giving each layout a score
# Instead of taking all of them at once (8,000 inputs) and coming to a decision from there. It's somewhat an experiment with a shared network


import gymnasium as gym
import numpy as np

from stable_baselines3 import DQN

import torch

from environment import make_placement_env
from clears_reward import ClearRewardWrapper
from dqn_action_mask_wrapper import DQNActionMaskWrapper

from candidate_policy import CandidateDQNPolicy
from masked_dqn import MaskedCandidateDQN

SEED = 42

def create_env():
    env = make_placement_env(render_mode="rgb_array")
    #env = gym.wrappers.HumanRendering(env)
    env = DQNActionMaskWrapper(env)
    env = ClearRewardWrapper(env)
    return env

def main(model_name):
    np.random.seed(SEED)
    env = create_env()
    model = MaskedCandidateDQN(CandidateDQNPolicy,
                 env,
                 learning_rate=1e-4,
                 buffer_size=500_000,
                 learning_starts=1_000,
                 batch_size=64,
                 gamma=1,
                 tau=1,
                 train_freq=4,
                 target_update_interval=10_000,
                 gradient_steps=1,
                 exploration_fraction=0.5,
                 exploration_initial_eps=1.0,
                 exploration_final_eps=0.05,
                 verbose=1,
                 tensorboard_log="./tensorboard",
                 device="auto",
                 seed=SEED)
    model.learn(total_timesteps=5_000_000, progress_bar=True)
    #model.learn(total_timesteps=500_000, progress_bar=True)
    model.save(model_name)
    env.close()

def continue_training(load_name, save_name, timesteps=100_000): # Total timestep goal
    env = create_env()
    np.random.seed(SEED)
    model = DQN.load(load_name, env=env)
    model.learn(total_timesteps=timesteps, reset_num_timesteps=False, progress_bar=True)
    model.save(save_name)
    env.close()

def linear_schedule(initial_value: float):
    def func(progress_remaining: float) -> float:
        return progress_remaining * initial_value
    return func

if __name__ == "__main__":
    main("tetris_dqnclears_mY-2_5000") #Format: m1 (Model 1) 100(100k timesteps)
    #continue_training("tetris_dqnclears_m1-6_10000", "tetris_dqnclears_m1-5_10000", 5_000_000)
    #for i in range(2, 24):
    #            continue_training(f"tetris_dqnclears_m1_{i * 1000}", f"tetris_dqnclears_m1_{(i+1)*1000}", 1_000_000)

    