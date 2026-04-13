"""
Deep Neural Network - Section 6 of paper
3 hidden layers, 128 neurons each, ReLU + Dropout(0.2), Sigmoid output
"""

import torch
import torch.nn as nn


class BreastCancerDNN(nn.Module):
    def __init__(self, input_dim=30):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 128),       nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 128),       nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 1),         nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


def build_model(input_dim=30):
    return BreastCancerDNN(input_dim)
