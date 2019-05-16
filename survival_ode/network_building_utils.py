"""
Train Survival Analysis with random data to test the full training procedure
"""

from survival_ode.models import HazardRate
import torch
import torch.nn as nn


class Lambda(nn.Module):
    def __init__(self, lambd):
        super().__init__()
        self.lambd = lambd

    def forward(self, x):
        return self.lambd(x)


def make_cell(input_dim, output_dim):
    layers = [nn.Linear(input_dim, output_dim), nn.SELU()]
    if output_dim > 1:
        layers.append(nn.BatchNorm1d(output_dim))
    return nn.Sequential(*layers)


def make_block(input_dim, output_dim, hidden_dim, num_layers):
    if num_layers < 2:
        raise ValueError(f"Number of layers must be >= 2. Received `num_layers`={num_layers}")
    layers = [make_cell(input_dim, hidden_dim)]
    for _ in range(num_layers - 2):
        layers.append(make_cell(hidden_dim, hidden_dim))
    layers.append(make_cell(hidden_dim, output_dim))
    return nn.Sequential(*layers)


def make_hazard_rate_network(dim_features, dim_encoding, **layer_specs):
    return HazardRate(
        covariates_encoder=make_block(
            dim_features, dim_encoding, **layer_specs["covariates_encoder"]
        ),
        time_encoder=make_block(1, dim_encoding, **layer_specs["time_encoder"]),
        output_block=nn.Sequential(
            make_block(2 * dim_encoding, 1, **layer_specs["output_block"]), Lambda(torch.exp)
        ),
    )
