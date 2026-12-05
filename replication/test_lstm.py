"""Checks for the LSTM cell inside their code. Run: .venv/Scripts/python.exe -m pytest replication/test_lstm.py -q (from the repository root, or run it inside replication/)"""

import pickle
import random
import time

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import torch

from lstm_cell import LSTMCell
from prnn.utils.agent import create_agent
from prnn.utils.env import make_env
from prnn.utils.predictiveNet import PredictiveNet
from prnn.utils.thetaRNN import thetaRNNLayer
from train_lstm import register

register()


@pytest.fixture(scope="module")
def world():
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    env = make_env("LRoom-18x18-v0", "farama-minigrid", "SpeedHD")
    return env, create_agent("LRoom-18x18-v0", env, "RandomActionAgent")


def make_net(env, hidden=256):
    return PredictiveNet(
        env, hidden_size=hidden, pRNNtype="Masked", bias_lr=0.1, bptttrunc=600, neuralTimescale=1, cell=LSTMCell
    )


def test_matches_torch_lstm():
    """With the same weights and no noise, the cell in their loop gives torch.nn.LSTM's output."""
    torch.manual_seed(1)
    n_in, n, steps = 7, 11, 20
    layer = thetaRNNLayer(LSTMCell, 1000, n_in, n)
    cell = layer.cell
    reference = torch.nn.LSTM(n_in, n, batch_first=True)
    # torch orders the blocks input, forget, candidate, output
    g, i, f, o = range(4)
    order = [i, f, g, o]
    with torch.no_grad():
        recurrent = torch.cat((cell.weight_hh, cell.weight_gates)).chunk(4)
        reference.weight_ih_l0.copy_(torch.cat([cell.weight_ih.chunk(4)[b] for b in order]))
        reference.weight_hh_l0.copy_(torch.cat([recurrent[b] for b in order]))
        reference.bias_ih_l0.copy_(torch.cat([cell.bias.chunk(4)[b] for b in order]))
        reference.bias_hh_l0.zero_()
    x = torch.rand(1, steps, n_in)
    h0 = torch.rand(1, 1, n) - 0.5
    noise = torch.zeros(1, steps, n)
    ours, _ = layer(x, internal=noise, state=h0)
    theirs, _ = reference(x, (h0, torch.zeros(1, 1, n)))
    assert torch.allclose(ours, theirs, atol=1e-5)


def test_all_weights_are_trained_and_loss_falls(world):
    env, agent = world
    net = make_net(env)
    cell = net.pRNN.rnn.cell
    in_optimizer = {id(p) for group in net.optimizer.param_groups for p in group["params"]}
    assert {id(p) for p in net.pRNN.parameters()} == in_optimizer
    assert torch.count_nonzero(cell.bias) == 0  # no identity or other addition at neuralTimescale 1

    before = {name: p.detach().clone() for name, p in net.pRNN.named_parameters()}
    start = time.time()
    net.trainingEpoch(env, agent, sequence_duration=600, num_trials=20)
    print(f"\n{(time.time() - start) / 20:.2f} s per sequence of 600 steps")
    for name, p in net.pRNN.named_parameters():
        assert not torch.equal(before[name], p), name
        assert torch.isfinite(p).all(), name
    loss = net.TrainingSaver["loss"].to_numpy(float)
    assert loss[-5:].mean() < loss[:5].mean()


def test_view_is_masked(world):
    env, agent = world
    net = make_net(env)
    obs, act, _, _ = env.collectObservationSequence(agent, 60)
    x, target, _ = net.pRNN.restructure_inputs(obs, act)
    views = x[0, :, : obs.shape[2]]
    shown = torch.arange(x.shape[1]) % 6 == 0
    assert torch.count_nonzero(views[~shown]) == 0
    assert torch.count_nonzero(views[shown]) > 0
    assert torch.equal(target, obs[:, : target.shape[1]])


def test_their_measurements_run_and_net_reloads(world, tmp_path, monkeypatch):
    env, agent = world
    monkeypatch.chdir(tmp_path)
    net = make_net(env)
    net.trainingEpoch(env, agent, sequence_duration=600, num_trials=1)
    _, _, decoder = net.calculateSpatialRepresentation(
        env, agent, timesteps=2000, trainDecoder=True, numBatches=50,
        saveTrainingData=True, calculatesRSA=True, sleepstd=0.03,
    )
    net.calculateDecodingPerformance(
        env, agent, decoder, timesteps=500, savename="t", savefolder="figs/", saveTrainingData=True
    )
    net.plotTuningCurvePanel(savename="t", savefolder="figs/")
    net.plotLearningCurve(savename="t", savefolder="figs/", incDecode=True)
    assert np.isfinite(float(net.TrainingSaver["sRSA"].dropna().iloc[-1]))
    net.saveNet("t")
    with open("nets/t.pkl", "rb") as f:
        assert isinstance(pickle.load(f).pRNN.rnn.cell, LSTMCell)
