"""Regression test for the E6 oracle's input timing.

The simulator writes x_t = W phi(x_{t-1}) + b_t (row t of activity_data is x_t,
row t of total_input_matrix is b_t). So x_{t+1} = W phi(x_t) + b_{t+1}, and the
oracle must subtract Cov(b_{t+1}, x_t). With every neuron observed in every
session the relation holds exactly row by row, so the oracle must return W to
rounding error. The earlier code subtracted Cov(b_t, x_t) and missed by about 0.1.
"""
import numpy as np
import torch

from experiments import core


def _dataset(seed, stim_gain=1.0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    return core.create_multinetwork_dataset(
        5, 1000, 15, 5, 15, 5, False, stim_gain,
        core.get_nonlinearity("tanh"), True, True, 0.0,
    )


def test_oracle_returns_W_when_every_neuron_is_observed():
    for seed in (1000, 1001, 1002):
        ds = _dataset(seed)
        W = ds["session0"]["connection_weights"]
        out = core.estimate_connectivity_weights(15, ds, True)
        assert np.abs(out["oracle_W"] - W).max() < 1e-8


def test_oracle_returns_W_without_stimulation():
    ds = _dataset(2000, stim_gain=0.0)
    W = ds["session0"]["connection_weights"]
    out = core.estimate_connectivity_weights(15, ds, True)
    assert np.abs(out["oracle_W"] - W).max() < 1e-8
