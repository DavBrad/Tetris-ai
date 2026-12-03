import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box
class DQNActionMaskWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.n_actions = env.action_space.n
        original_shape = env.observation_space.shape
        self.original_size = int(np.prod(original_shape))
        self.observation_space = Box(
            low=0,
            high=max(
                1,
                float(np.max(env.observation_space.high))
            ),
            shape=(self.original_size + self.n_actions,),
            dtype=np.float32
        )

    def observation(self, observation):
        grouped_env = self.env
        while not hasattr(grouped_env, "legal_actions_mask"):
            grouped_env = grouped_env.env
        

        mask = grouped_env.legal_actions_mask.astype(np.float32)
        observation = observation.astype(np.float32).flatten()
        return np.concatenate([
            observation,
            mask
        ])