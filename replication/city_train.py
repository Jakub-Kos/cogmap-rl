"""Masked (or, with --variant NextStep, next-step) prediction on an exported world (the street grid with our
observation, later a piece of Copenhagen), with their network code and our LSTM cell.

    cd replication; ../.venv/bin/python city_train.py runs/city/streets_coarse.npz --seed 1 --sequences 40000

Network, masking (observation every 6th step, k = 5), noise, dropout, loss, optimiser and training step are theirs
(PredictiveNet.trainStep). Ours: the world (streets_export.py), the walk (any exit, turning back 10 times less likely),
the action input (chosen exit sector + heading before it) and the measurements below.

Measured on fixed walks (15,000 steps to fit, 5,000 to test), before training and every --every sequences:
    sRSA            Spearman of cosine distance between states and distance between places (straight line, and
                    number of street hops)
    unseen / seen   mean error in metres of a ridge regression to (x, y), inside / outside 100 m blocks left out of
                    its fit
The same numbers for the raw observation are printed first. Step 0 is the untrained network.
"""

import argparse
import contextlib
import io
import random
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
    warnings.simplefilter("ignore")
    from prnn.utils.predictiveNet import PredictiveNet
    from lstm_cell import LSTMCell
    from train_lstm import register
    from unseen import LAMBDAS, ridge

SECTORS, TURN_BACK_WEIGHT = 12, 0.1
BLOCK_M, FOLDS, PAIRS = 100.0, 5, 200_000


class World:
    def __init__(self, path):
        data = np.load(path)
        self.obs = torch.tensor(data["obs"], dtype=torch.float32)
        self.node, self.xy, self.moves = data["node"], data["xy"], data["moves"]
        self.heading, back = data["heading"], data["back"]
        weight = (self.moves >= 0).astype(float)
        turning = back >= 0
        weight[turning, back[turning]] *= TURN_BACK_WEIGHT
        self.cumulative = np.cumsum(weight / weight.sum(1, keepdims=True), axis=1)
        self.hops = self._hops()

    def _hops(self):
        n = len(self.xy)
        next_nodes = [set() for _ in range(n)]
        for s, row in enumerate(self.moves):
            next_nodes[self.node[s]].update(self.node[row[row >= 0]].tolist())
        hops = np.full((n, n), -1)
        for start in range(n):
            hops[start, start], queue = 0, [start]
            for u in queue:
                for v in next_nodes[u]:
                    if hops[start, v] < 0:
                        hops[start, v] = hops[start, u] + 1
                        queue.append(v)
        return hops

    def walk(self, rng, steps):
        """states s_0..s_steps and the exit sector chosen in each of the first `steps`."""
        states, sectors = np.empty(steps + 1, int), np.empty(steps, int)
        states[0] = rng.integers(len(self.node))
        draws = rng.random(steps)
        for t in range(steps):
            s = states[t]
            sectors[t] = np.searchsorted(self.cumulative[s], draws[t] * self.cumulative[s, -1], side="right")
            states[t + 1] = self.moves[s, sectors[t]]
        assert (states >= 0).all()
        return states, sectors

    def tensors(self, states, sectors):
        """What their network takes: obs [1, steps+1, values], act [1, steps, 12 sectors + 4 headings]."""
        steps = len(sectors)
        act = torch.zeros(1, steps, SECTORS + 4)
        t = torch.arange(steps)
        act[0, t, torch.tensor(sectors)] = 1
        act[0, t, SECTORS + torch.tensor(self.heading[states[:steps]])] = 1
        return self.obs[states][None], act


class Shell:
    """All their network needs to know about an environment."""

    def __init__(self, obs_size):
        self.obs_size = obs_size

    def getObsSize(self):
        return self.obs_size

    def getActSize(self):
        return SECTORS + 4


def make_net(world, hidden, variant="Masked"):
    register()
    return PredictiveNet(
        Shell(world.obs.shape[1]), pRNNtype=variant, hidden_size=hidden, cell=LSTMCell, neuralTimescale=1,
        bias_lr=0.1, bptttrunc=600,
    )


def fold_of(xy):
    bx, by = np.floor(xy / BLOCK_M).astype(int).T
    return (bx + 2 * by) % FOLDS


def blocks_error(fit_x, fit_xy, test_x, test_xy):
    """Mean error in metres (unseen, seen), ridge strength chosen inside the fitting data."""
    fit_fold, test_fold = fold_of(fit_xy), fold_of(test_xy)
    y, test_y = torch.tensor(fit_xy), torch.tensor(test_xy)

    def error(model, x, target):
        w, mean, scale, y_mean = model
        return torch.linalg.norm(((x - mean) / scale) @ w + y_mean - target, dim=1)

    unseen, seen = [], []
    for f in range(FOLDS):
        left_in, check = fit_fold != f, fit_fold == (f + 1) % FOLDS
        inner = left_in & ~check
        scores = [error(m, fit_x[check], y[check]).mean() for m in ridge(fit_x[inner], y[inner], LAMBDAS)]
        model = next(ridge(fit_x[left_in], y[left_in], [LAMBDAS[int(np.argmin(scores))]]))
        out = test_fold == f
        unseen.append(error(model, test_x[out], test_y[out]))
        seen.append(error(model, test_x[~out], test_y[~out]))
    return torch.cat(unseen).mean().item(), torch.cat(seen).mean().item()


def measure(world, fit_x, fit_states, test_x, test_states):
    fit_node, test_node = world.node[fit_states], world.node[test_states]
    fit_xy, test_xy = world.xy[fit_node], world.xy[test_node]
    i, j = np.random.default_rng(0).integers(len(fit_x), size=(2, PAIRS))
    x = fit_x.numpy()
    unit = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-9)
    cos = 1 - (unit[i] * unit[j]).sum(1)
    straight = spearmanr(cos, np.linalg.norm(fit_xy[i] - fit_xy[j], axis=1)).statistic
    hops = spearmanr(cos, world.hops[fit_node[i], fit_node[j]]).statistic
    unseen, seen = blocks_error(fit_x, fit_xy, test_x, test_xy)
    return straight, hops, unseen, seen


class Evaluation:
    def __init__(self, world, fit_steps=15000, test_steps=5000):
        rng = np.random.default_rng(1000)
        self.world = world
        self.walks = [world.walk(rng, fit_steps), world.walk(rng, test_steps)]

    def raw(self):
        (fit, _), (test, _) = self.walks
        return measure(self.world, self.world.obs[fit[:-1]].double(), fit[:-1],
                       self.world.obs[test[:-1]].double(), test[:-1])

    def constant_error(self):
        fit_xy, test_xy = (self.world.xy[self.world.node[s[:-1]]] for s, _ in self.walks)
        blank = [torch.zeros(len(xy), 1, dtype=torch.float64) for xy in (fit_xy, test_xy)]
        return blocks_error(blank[0], fit_xy, blank[1], test_xy)

    def network(self, net):
        features, states = [], []
        with torch.random.fork_rng(), torch.no_grad():
            torch.manual_seed(1000)
            for s, a in self.walks:
                obs, act = self.world.tensors(s, a)
                _, _, h = net.predict(obs, act)
                h = h.mean(dim=0).double()
                features.append(h)
                states.append(s[: len(h)])
        return measure(self.world, features[0], states[0], features[1], states[1])


def row(label, values, extra=""):
    print(f"{label:>16s} {values[0]:8.3f} {values[1]:8.3f} {values[2]:10.1f} {values[3]:8.1f}  {extra}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("world")
    p.add_argument("--seed", type=int, default=8)
    p.add_argument("--sequences", type=int, default=8000)
    p.add_argument("--every", type=int, default=1000)
    p.add_argument("--seqdur", type=int, default=600)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--variant", choices=["Masked", "NextStep"], default="Masked")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    warnings.simplefilter("ignore")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out or f"runs/city/{Path(args.world).stem}-{args.variant}-lstm{args.hidden}-s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)

    world = World(args.world)
    evaluation = Evaluation(world)
    net = make_net(world, args.hidden, args.variant)
    walks = np.random.default_rng(args.seed)

    print(f"{len(world.xy)} nodes, observation {world.obs.shape[1]}, LSTM {args.hidden}, seed {args.seed}, {args.variant}")
    print(f"constant guess: {evaluation.constant_error()[0]:.1f} m")
    print(f"{'':>16s} {'sRSA':>8s} {'sRSA hop':>8s} {'unseen m':>10s} {'seen m':>8s}")
    row("raw observation", evaluation.raw())
    row("sequences 0", evaluation.network(net))

    losses, start = [], time.time()
    for n in range(1, args.sequences + 1):
        obs, act = world.tensors(*world.walk(walks, args.seqdur))
        losses.append(net.trainStep(obs, act)[0])
        if n % args.every == 0 or n == args.sequences:
            row(f"sequences {n}", evaluation.network(net),
                f"loss {np.mean(losses):.4f}  {(time.time() - start) / 60:.0f} min")
            losses = []
            torch.save(net.pRNN.state_dict(), out / "weights.pt")
    print("done")


if __name__ == "__main__":
    main()
