"""Raw-view control: their linear decoder and sRSA, on the raw input and on saved networks, over the same walks.

    .venv/Scripts/python.exe replication/controls.py "replication/runs/nets/*x*/*.pkl" --seed 1     (Linux: .venv/bin/python)

Settings follow calculateSpatialRepresentation / calculateDecodingPerformance: fit on 15,000 steps (5,000 updates
of half the data), score city-block error on a new 2,000-step walk, sRSA on the 15,000-step walk.
Their package is imported unchanged. Pickle: only load networks you trained yourself.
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
    from prnn.analysis.representationalGeometryAnalysis import representationalGeometryAnalysis as RGA
    from prnn.utils.agent import create_agent
    from prnn.utils.Architectures import MaskedRNN
    from prnn.utils.env import make_env
    from prnn.utils.LinearDecoder import linearDecoder
    import streets  # noqa: F401  (registers the street world)


def walk(env, agent, steps):
    obs, act, state, _ = env.collectObservationSequence(agent, steps, discretize=True)
    return obs, act, state


def features(obs, act, masked, nets):
    """name -> [time x features] for one walk."""
    steps = act.shape[1]
    out = {"raw view, every step": obs[0, :steps]}
    out["masked net's input (k=5)"] = masked.restructure_inputs(obs, act)[0][0]
    for name, net in nets.items():
        with torch.no_grad():
            _, _, h = net.predict(obs, act)
        out[name] = h.mean(dim=0)
    return out


def single_view(obs, state):
    """Share of time steps whose exact view only ever occurs at one position, in this walk."""
    views = obs[0].numpy()
    positions = {}
    for view, pos in zip(views, state["agent_pos"]):
        positions.setdefault(view.tobytes(), set()).add(tuple(pos))
    unique = [len(positions[v.tobytes()]) == 1 for v in views]
    return float(np.mean(unique)), len(positions)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("nets", nargs="*", help="saved networks (.pkl), globs allowed")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--env", default="LRoom-18x18-v0", help="LRoom-Streets-18x18-v0 for the street world")
    p.add_argument("--fit-steps", type=int, default=15000)
    p.add_argument("--test-steps", type=int, default=2000)
    p.add_argument("--updates", type=int, default=5000)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    nets = {}
    for path in [x for arg in args.nets for x in sorted(glob.glob(arg))]:
        with open(path, "rb") as f:
            nets[Path(path).parent.name] = pickle.load(f)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = make_env(args.env, "farama-minigrid", "SpeedHD")
        agent = create_agent(args.env, env, "RandomActionAgent")
        env.env.reset(seed=args.seed)
        fit_obs, fit_act, fit_state = walk(env, agent, args.fit_steps)
        test_obs, test_act, test_state = walk(env, agent, args.test_steps)
        masked = MaskedRNN(env.getObsSize(), env.getActSize(), k=5)
        fit = features(fit_obs, fit_act, masked, nets)
        test = features(test_obs, test_act, masked, nets)
    # not in their code: same view scaled to zero mean and unit variance, so weight decay does not handicap it
    mean, std = fit["raw view, every step"].mean(0), fit["raw view, every step"].std(0).clamp_min(1e-6)
    for data in (fit, test):
        data["raw view, standardised"] = (data["raw view, every step"] - mean) / std

    share, n_views = single_view(fit_obs, fit_state)
    print(f"walk seed {args.seed}: {n_views} distinct views; {share:.1%} of steps have a view seen at one position only")
    print(f"{'features':32s} {'sRSA':>6s} {'error mean':>11s} {'median':>7s} {'exact':>6s}")

    size = (env.width, env.height)
    for name, x in fit.items():
        x = x.detach().clone()
        n = len(x)
        labels = torch.tensor(np.ravel_multi_index(fit_state["agent_pos"][:n].T, size))
        (srsa, _), _, _, _ = RGA.calculateRSA_space(RGA, {"state": fit_state, "h": x.numpy()})
        decoder = linearDecoder(x.shape[1], size[0] * size[1])
        with contextlib.redirect_stdout(io.StringIO()):
            decoder.train(x, labels, batchSize=0.5, numBatches=args.updates)
        with torch.no_grad():
            cells, _ = decoder.decode(test[name])
        decoded = np.stack(np.unravel_index(cells.numpy(), size), axis=1)
        error = np.abs(decoded - test_state["agent_pos"][: len(decoded)]).sum(axis=1)
        print(
            f"{name:32s} {srsa:6.3f} {error.mean():11.2f} {np.median(error):7.1f} {np.mean(error == 0):6.1%}",
            flush=True,
        )


if __name__ == "__main__":
    main()
