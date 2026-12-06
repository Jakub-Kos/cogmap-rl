"""Unseen-places test (our addition, not in their code or paper): can position be decoded at places left out of the fit?

    .venv/Scripts/python.exe replication/unseen.py "replication/runs/nets/*x*/*.pkl" --seeds 1 2 3     (Linux: .venv/bin/python)

Their decoder picks one of the room's squares, so it can never name a square it was not fitted on. Here a ridge
regression predicts (x, y) instead. The room is cut into 3x3 blocks, split into 5 groups. For each group the decoder
is fitted on a walk WITHOUT the steps spent in those blocks, and scored on a second walk, inside them ("unseen") and
outside them ("seen"). Every square is unseen once. The ridge strength is chosen using another left-out group from the
fitting data only. Error is city-block distance in squares.

Read a network as generalising only if its unseen error is clearly below the constant guess, the raw view and the
untrained networks. A failure does not prove there is no map: the readout here is linear.

Pickle: only load networks you trained yourself.
"""

import argparse
import contextlib
import glob
import io
import pickle
import random
import warnings
from pathlib import Path

import numpy as np
import torch

with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
    warnings.simplefilter("ignore")
    from prnn.utils.agent import create_agent
    from prnn.utils.env import make_env
    from prnn.utils.predictiveNet import PredictiveNet
    import streets  # noqa: F401  (registers the street world)

FOLDS, BLOCK = 5, 3
LAMBDAS = np.logspace(-5, 2, 15)


def fold_of(pos):
    """Group (0..4) of the 3x3 block each position lies in. Positions start at 1 (0 is the wall)."""
    bx, by = ((pos - 1) // BLOCK).T
    return (bx + 2 * by) % FOLDS


def ridge(x, y, lambdas):
    """One (weights, mean, scale, y mean) per ridge strength."""
    mean, scale = x.mean(0), x.std(0).clamp_min(0.05)
    z = (x - mean) / scale
    y_mean = y.mean(0)
    gram, cross = z.T @ z / len(z), z.T @ (y - y_mean) / len(z)
    values, vectors = torch.linalg.eigh(gram)
    projected = vectors.T @ cross
    for lam in lambdas:
        yield vectors @ (projected / (values.clamp_min(0) + lam)[:, None]), mean, scale, y_mean


def errors(model, x, y, low, high):
    w, mean, scale, y_mean = model
    guess = (((x - mean) / scale) @ w + y_mean).clamp(low, high)
    return (guess - y).abs().sum(1)


def unseen_test(fit_x, fit_pos, test_x, test_pos):
    """Errors on the test walk, pooled over groups: (unseen, seen)."""
    low, high = float(fit_pos.min()), float(fit_pos.max())
    fit_fold, test_fold = fold_of(fit_pos), fold_of(test_pos)
    fit_y = torch.tensor(fit_pos, dtype=torch.float64)
    test_y = torch.tensor(test_pos, dtype=torch.float64)
    unseen, seen = [], []
    for fold in range(FOLDS):
        left_in = fit_fold != fold
        check = fit_fold == (fold + 1) % FOLDS
        inner = left_in & ~check
        scores = [errors(m, fit_x[check], fit_y[check], low, high).mean() for m in ridge(fit_x[inner], fit_y[inner], LAMBDAS)]
        lam = LAMBDAS[int(np.argmin(scores))]
        model = next(ridge(fit_x[left_in], fit_y[left_in], [lam]))
        out = test_fold == fold
        unseen.append(errors(model, test_x[out], test_y[out], low, high))
        seen.append(errors(model, test_x[~out], test_y[~out], low, high))
    return torch.cat(unseen).numpy(), torch.cat(seen).numpy()


def untrained_nets(env):
    torch.manual_seed(8)
    nets = {"untrained (500)": PredictiveNet(env, hidden_size=500, pRNNtype="Masked", bptttrunc=600)}
    from lstm_cell import LSTMCell
    from train_lstm import register

    register()
    torch.manual_seed(8)
    nets["untrained LSTM (256)"] = PredictiveNet(
        env, hidden_size=256, pRNNtype="Masked", bptttrunc=600, neuralTimescale=1, cell=LSTMCell
    )
    return nets


def features(obs, act, state, nets, rng):
    """name -> [time x features] for one walk."""
    steps = act.shape[1]
    pos = state["agent_pos"][:steps]
    out = {
        "check: true position + noise": torch.tensor(pos + rng.normal(0, 0.5, pos.shape)),
        "raw view": obs[0, :steps].double(),
    }
    for name, net in nets.items():
        with torch.no_grad():
            _, _, h = net.predict(obs, act)
        out[name] = h.mean(dim=0)[:steps].double()
    return out, pos


def run(seed, paths, fit_steps, test_steps, env_name="LRoom-18x18-v0"):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = make_env(env_name, "farama-minigrid", "SpeedHD")
        agent = create_agent(env_name, env, "RandomActionAgent")
        nets = untrained_nets(env)
        for path in paths:
            with open(path, "rb") as f:
                nets[Path(path).parent.name] = pickle.load(f)
        torch.manual_seed(seed)
        env.env.reset(seed=seed)
        fit_obs, fit_act, fit_state, _ = env.collectObservationSequence(agent, fit_steps, discretize=True)
        test_obs, test_act, test_state, _ = env.collectObservationSequence(agent, test_steps, discretize=True)
        fit, fit_pos = features(fit_obs, fit_act, fit_state, nets, rng)
        test, test_pos = features(test_obs, test_act, test_state, nets, rng)

    results = {}
    # constant guess: ignores the features and always answers the middle of the fitted places
    blank = (torch.zeros(len(fit_pos), 1, dtype=torch.float64), torch.zeros(len(test_pos), 1, dtype=torch.float64))
    for name, (x, t) in {"constant guess": blank, **{k: (fit[k], test[k]) for k in fit}}.items():
        unseen, seen = unseen_test(x, fit_pos, t, test_pos)
        results[name] = (unseen.mean(), np.median(unseen), seen.mean(), np.median(seen))
    return results


def table(title, results):
    print(title)
    print(f"{'features':32s} {'unseen mean':>11s} {'median':>7s} {'seen mean':>10s} {'median':>7s}")
    for name, (um, ud, sm, sd) in results.items():
        print(f"{name:32s} {um:11.2f} {ud:7.2f} {sm:10.2f} {sd:7.2f}")
    print(flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("nets", nargs="*", help="saved networks (.pkl), globs allowed")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--fit-steps", type=int, default=15000)
    p.add_argument("--test-steps", type=int, default=5000)
    p.add_argument("--env", default="LRoom-18x18-v0", help="LRoom-Streets-18x18-v0 for the street world")
    args = p.parse_args()
    paths = [x for arg in args.nets for x in sorted(glob.glob(arg))]

    everything = []
    for seed in args.seeds:
        everything.append(run(seed, paths, args.fit_steps, args.test_steps, args.env))
        table(f"walk seed {seed}", everything[-1])
    mean = {k: np.mean([r[k] for r in everything], axis=0) for k in everything[0]}
    table(f"mean of {len(args.seeds)} walks", mean)


if __name__ == "__main__":
    main()
