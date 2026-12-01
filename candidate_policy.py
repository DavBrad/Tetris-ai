import torch
import torch.nn as nn

from stable_baselines3.dqn.policies import DQNPolicy, QNetwork

class CandidateQNetwork(QNetwork):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.q_net = nn.Sequential(
            nn.Linear(200, 256),
            nn.ReLU(),

            nn.Linear(256, 256),
            nn.ReLU(),

            nn.Linear(256, 1)
        )

    def forward(self, obs):
        features = self.extract_features(
            obs,
            self.features_extractor
        )

        batch_size = features.shape[0]

        candidates = features.reshape(
            batch_size, 40, 200
        )

        scores = self.q_net(candidates) # Apply same network to all 40 candidates

        return scores.squeeze(-1) # (batch, 40)

class CandidateDQNPolicy(DQNPolicy):
    def make_q_net(self):
        net_args = self._update_features_extractor(
            self.net_args,
            features_extractor=None
        )
        return CandidateQNetwork(**net_args)