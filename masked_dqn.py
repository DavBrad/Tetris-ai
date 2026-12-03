
import numpy as np
from stable_baselines3 import DQN


class MaskedCandidateDQN(DQN):

    def predict(
        self,
        observation,
        state=None,
        episode_start=None,
        deterministic=False
    ):
        obs = np.asarray(observation)

        single = obs.ndim == 1

        if single:
            obs = obs.reshape(1, -1)

        # Get legal-action masks for every environment
        masks = obs[:, 8000:8040].astype(bool)

        # First calculate greedy actions using the masked Q-network.
        # deterministic=True prevents SB3's own random exploration.
        greedy_actions, state = super().predict(
            observation,
            state=state,
            episode_start=episode_start,
            deterministic=True
        )

        actions = np.asarray(greedy_actions).reshape(-1).copy()

        # Apply epsilon-greedy exploration ourselves
        if not deterministic:
            for i, mask in enumerate(masks):

                if np.random.random() < self.exploration_rate:

                    legal_actions = np.flatnonzero(mask)

                    if len(legal_actions) == 0:
                        raise RuntimeError(
                            "No legal actions available!"
                        )

                    actions[i] = np.random.choice(legal_actions)

        if single:
            actions = actions[0]

        return actions, state

    def _random_legal_actions(self, observations):
        masks = observations[:, 8000:8040].astype(bool)

        actions = []

        for mask in masks:
            legal = np.flatnonzero(mask)

            if len(legal) == 0:
                raise RuntimeError("No legal actions available!")

            actions.append(np.random.choice(legal))

        return np.asarray(actions)

    def _sample_action(
        self,
        learning_starts,
        action_noise=None,
        n_envs=1
    ):
        if self.num_timesteps < learning_starts:
            actions = self._random_legal_actions(self._last_obs)
        else:
            actions, _ = self.predict(
                self._last_obs,
                deterministic=False
            )

        actions = np.asarray(actions).reshape(n_envs)

        return actions, actions