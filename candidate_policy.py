import torch
import torch.nn as nn

from stable_baselines3.dqn.policies import DQNPolicy, QNetwork

class CandidateQNetwork(QNetwork):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


       #MX1
        # self.q_net = nn.Sequential(
        #     nn.Linear(200, 256),
        #     nn.ReLU(),

        #     nn.Linear(256, 256),
        #     nn.ReLU(),

        #     nn.Linear(256, 1)
        # )
        
        #MX2
        # self.q_net = nn.Sequential(
        #      nn.Linear(200, 64),
        #      nn.ReLU(),

        #      nn.Linear(64, 64),
        #      nn.ReLU(),

        #      nn.Linear(64, 1)
        #  )

        #MX3, Simple model with just 1 hidden layer with 512 neurons
        # self.q_net = nn.Sequential(
        #       nn.Linear(200, 512),
        #       nn.ReLU(),

        #       nn.Linear(512, 1)
        #   )

        #MX4, Deep and more narrow network, three layers of 64 neurons each
        # self.q_net = nn.Sequential(
        #             nn.Linear(200, 64),
        #             nn.ReLU(),
        
        #             nn.Linear(64, 64),
        #             nn.ReLU(),

        #             nn.Linear(64, 64),
        #             nn.ReLU(),
        
        #             nn.Linear(64, 1)
        #         )

        #MX5
        # self.q_net = nn.Sequential(
        #             nn.Linear(200, 128),
        #             nn.ReLU(),
        
        #             nn.Linear(128, 128),
        #             nn.ReLU(),
        
        #             nn.Linear(128, 1)
        #         )

        #MX6 
        self.q_net = nn.Sequential(
                    nn.Linear(200, 512),
                    nn.ReLU(),
        
                    nn.Linear(512, 512),
                    nn.ReLU(),
        
                    nn.Linear(512, 1)
                )

        #MX7, Deep and wide network, three hidden layers with 256 neurons each
        # self.q_net = nn.Sequential(
        #                     nn.Linear(200, 256),
        #                     nn.ReLU(),
                
        #                     nn.Linear(256, 256),
        #                     nn.ReLU(),
        
        #                     nn.Linear(256, 256),
        #                     nn.ReLU(),
                
        #                     nn.Linear(256, 1))

        #MX8, Shallow and very wide network, one hidden layer with 2048 neurons
        # self.q_net = nn.Sequential(
        #         nn.Linear(200, 1024),
        #         nn.ReLU(),

        #         nn.Linear(1024, 1024),
        #         nn.ReLU(),

        #         nn.Linear(1024, 1)
        #     )
        
        
                  

    def forward(self, obs):
        features = self.extract_features(
            obs,
            self.features_extractor
        )

        batch_size = features.shape[0]

        candidates = features[:, :8000].reshape(
            batch_size, 40, 200
        )

        mask = features[:, 8000:8040].bool()

        scores = self.q_net(candidates).squeeze(-1) # Apply same network to all 40 candidates, (batch, 40)

        # Prevent illegal actions from being selected
        scores = scores.masked_fill(~mask, -1e9) 

        return scores

class CandidateDQNPolicy(DQNPolicy):
    def make_q_net(self):
        net_args = self._update_features_extractor(
            self.net_args,
            features_extractor=None
        )
        return CandidateQNetwork(**net_args)