import argparse, os
from cogmap.env import CityNavEnv
from dqn import DRQN
import torch

EXPERIMENT_CONFIGS = {
    "exp1": {
        "hid": 256,
        "seq_len": 16,
        "burn_in": 8,
        "curriculum": False,
        "her_k": 0,
        "rnd_coef": 0.0,
    },
    "exp2": {
        "hid": 128,
        "seq_len": 32,
        "burn_in": 16,
        "curriculum": True,
        "her_k": 4,
        "rnd_coef": 0.0,
    },
    "exp3": {
        "hid": 512,
        "seq_len": 16,
        "burn_in": 8,
        "curriculum": False,
        "her_k": 0,
        "rnd_coef": 0.1,
    },
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--untrained", action="store_true", help="skip loading: random-weights control")
    ap.add_argument("--weight-seed", type=int, default=0, help="seed of the random weights (untrained control)")
    ap.add_argument("--exps", nargs="+", default=["all"], help="experiment names, or 'all'")
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--step", type=int, default=None, help="checkpoint step (default: latest)")
    ap.add_argument("--n", type=int, default=100, help="start positions (shared by all difficulties)")
    ap.add_argument("--epsilon", type=float, default=0.0)
    ap.add_argument("--save-c", action="store_true", help="also save the cell state c")
    ap.add_argument("--save-input", action="store_true", help="also save the LSTM input (fc1 output)")
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--radius", type=float, default=900)
    ap.add_argument("--fmt", choices=["csv", "parquet"], default="parquet")
    ap.add_argument("--out", default="data/probe")
    a = ap.parse_args()

    env = CityNavEnv(radius=a.radius)
    if a.untrained:
        exps = [f"untrained_s{a.weight_seed}"]          # one random-weights control, no checkpoint needed
    else:
        exps = sorted(os.listdir("checkpoints")) if a.exps == ["all"] else a.exps

    for exp in exps:
        out_path = os.path.join(a.out, f"{exp}.{a.fmt}")
        if os.path.exists(out_path):
            print(f"[skip] {exp}: {out_path} already exists")
            continue
        torch.manual_seed(a.weight_seed)
        dqn = DRQN(env, hid=a.hid, replay_size=10, batch_size=1, seq_len=16, burn_in=8,
                curriculum=False, her_k=0, rnd_coef=0.0, testing=True)     # only the network is needed
        
        if not a.untrained:
            try:
                dqn.load_checkpoint(os.path.join("checkpoints", exp), "drqn", step=a.step, load_buffer=False)
            except (FileNotFoundError, RuntimeError) as e:
                print(f"[skip] {exp}: {e}")
                continue
        print(f"=== {exp} ===")
        dqn.collect_probe_data(out_path, n_episodes=a.n, seed=a.seed, epsilon=a.epsilon,
                            save_c=a.save_c, save_input=a.save_input)