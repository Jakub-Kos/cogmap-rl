# cogmap-rl

**Can an RL agent form a human-like cognitive map?**

Authors: Jakub Kos, Iván Sánchez Gala · *AI in Games & Simulations*, ITU Copenhagen (Erasmus 2026) · report: [paper/](paper/)

We ask whether an agent that sees only what a pedestrian sees (heading, street layout, landmarks in line of sight,
surroundings; never its coordinates) builds an internal map of a real city (Copenhagen, OpenStreetMap), and whether we
can decode that map from its recurrent memory.

**What we found.**
- An RL agent (DRQN, 17 variants) learns to reach its goals (77 to 84 % success) but its hidden state holds almost no
  position (586 to 781 m of error at places left out of the fit, raw observation 708 m).
- So we replicated Levenstein et al. 2024 (a network that only predicts its next observation builds a map of a room)
  and changed the setup one step at a time until it was our city. The map survives every step: it is sharp on a piece of
  Copenhagen (26 m error at left-out places, against 109 m from the raw observation) and weaker on the whole city
  (110 to 153 m with 256 units, 79 to 97 m with 512 units, against 708 m).

| Step | World | Masked prediction (left-out error) | Next-step |
|---|---|---|---|
| 1 | their room | 0.72 to 0.76 squares (raw view 7.4) | 1.2 to 1.3 |
| 2 | same room, our LSTM | 0.51 to 0.63 | |
| 3 | street grid | 1.2 to 2.2 squares | 3.3 to 5.3 |
| 4 | street grid, our observation | 15 to 16 m (raw 144 m) | 23 to 24 m |
| 5 | Copenhagen, 258 nodes | 26 m (raw 109 m) | 29 m |
| 5 | Copenhagen, 2012 nodes | 110 to 153 m (512 units: 79 to 97 m; raw 708 m) | 148 to 197 m |
| 6 | RL agents | 586 to 781 m (not the same training time) | |

Details, numbers per seed and what did not work: [plan.md](plan.md) and the report in [paper/](paper/).

## Layout

```
plan.md                the plan, step by step, with the results of each step
replication/           steps 1 to 5: run scripts, training, measures, tests (see below)
paper/                 the report (AAAI template, 8 pages + appendix)
RL/                    step 6: the DRQN agents (Iván): dqn.py, probes, success rates, route plots
src/cogmap/env/        OSM -> graph pipeline, features, Gymnasium env, rendering, coarse observation
src/cogmap/agents/     HER helpers
third_party/pRNN/      Levenstein et al. code, unmodified (submodule, commit 316ac4cf)
data/                  built Copenhagen graph (committed), RL probe tables
docs/                  course instructions, project plan, reading notes
```

## Reproducing the experiments (steps 1 to 5)

Every step has a git tag with the code as it was for that step: `git checkout step-1` ... `step-5`.
Training is on CPU; the runs took from about 7 to 74 hours (six at the same time on a 12-core PC), see the report.

```bash
git clone --recurse-submodules https://github.com/Jakub-Kos/cogmap-rl && cd cogmap-rl
bash replication/setup.sh              # Linux, Python 3.12; installs CPU torch and their package prnn (versions in replication/requirements.lock.txt)
cd replication
```

| Step | What | Run (see the header of each script for the arguments) |
|---|---|---|
| 1, 2 | their room, their cell or our LSTM | `./run.sh <Masked\|NextStep\|LSTM> <seed> <epochs> <sequences per epoch> [threads]` (80 x 1000 = 80,000 sequences) |
| 3 | street grid | `./run_streets.sh <Masked\|NextStep> <seed> <epochs> <sequences per epoch>` |
| 4 | street grid, our observation | `./run_streets_coarse.sh <Masked\|NextStep> <seed> <sequences>` (40,000) |
| 5 | Copenhagen cut-out or whole city | `python city_export.py <radius m> <out.npz>`, then `./run_city.sh <world.npz> <Masked\|NextStep> <seed> <sequences>` (40,000 cut-out, 100,000 whole city) |
| 5 | larger network, longer sequences | `python city_train.py city_full.npz --variant Masked --seed 1 --hidden 512 --sequences 100000` and `--seqdur 1200` |

Measures and pictures: `unseen.py` (left-out places), `controls.py` (raw view, untrained, constant guess), `isomap.py`,
`city_isomap.py`, `city_isomap_h512.py`, `city_decoded.py` (decoded positions at left-out places). Tests: `test_lstm.py`,
`test_streets.py`, `test_streets_export.py`, and `pytest` in the repository root for the environment.

The settings (loss, trajectories, evaluation walks, seeds) are written out in the Method and Environments sections of the report.

## RL agents (step 6)

`RL/dqn.py` trains a DRQN on `CityNavEnv` (needs the quick start below, a GPU helps). The agent variants are switches
in the `DRQN(...)` call at the bottom of the file (`curriculum`, `her_k`, `rnd_coef`, `aux_coef`) and are encoded in the
model names of the report (`aux05_04rnd600k_curr_he` = auxiliary loss 0.5, RND 0.4, 600k steps, curriculum, HER).
`RL/success_rates.py` gives the success table, `RL/analyze_probe.py` the probe of the hidden states,
`RL/route_plots.py` the routes. Results are in `data/probe*/` and `figures/routes/`.

## Environment (`src/cogmap/env`)

```
OSM roads + building footprints ──► graph (intersections + street nodes ~36 m apart)
                                    └─► per node: line of sight to landmarks (blocked by
                                        buildings), surroundings, street features
                                        └─► CityNavEnv (Gymnasium): egocentric observation
```

| Observation | Description |
|---|---|
| heading | sin/cos of the compass heading (direction of the last move) |
| exits | which of 12 egocentric 30° sectors have a road leaving the node |
| street | road type, lanes, number of exits, bridge, distance to junction |
| surroundings | building density, green, water, traffic light (50 m buffer) |
| landmarks | per landmark: visible, relative bearing (sin/cos), distance |
| goal | one-hot of the target landmark |

Action: `Discrete(12)` — leave through the exit in that sector (no road there = stay put).
Reward: −1 per step, 0 on reaching the goal. Position is exposed only via `env.position`
for probing (RQ1), never in the observation.

## Modelling choices

Numbers below were measured on the Copenhagen data used here (900 m radius, cyclist network, 2,012 nodes);
re-measure them if the street profile or area changes.

| Choice | What we do | Why |
|---|---|---|
| **Traveller** | "Cyclist" network: roads, pedestrian/living streets, service roads and cycle tracks; no footpaths or sidewalks (`car` profile also available) | The `walk` network duplicates every street with sidewalks; a car network misses pedestrian streets and island areas |
| **One-way streets** | Ignored: every street is traversable both ways | 44% of street segments are one-way. Enforcing them would leave only 84% of intersections strongly connected, forbid turning back and make routes asymmetric. A cyclist/pedestrian is not bound by car rules, and a map that supports reversing a route is what RQ1 tests. One-ways or closures could later serve as the detour test (RQ2) |
| **Dual carriageways** | Not collapsed; only OSM junction clusters closer than 12 m are merged | About 10% of nodes have a parallel twin <15 m away (position error is below the 36 m node spacing); collapsing parallel roads is fragile |
| **Node spacing** | 36 m (`build_city(spacing=...)`) | 18 m doubles trips (34 → 69 steps) and makes 88% of nodes forced forward/back moves, adding no decisions; 54 m gives 23-step trips |
| **Action space** | 12 egocentric 30° sectors | At 7% of nodes two exits are <30° apart, so only one is selectable in that direction |
| **Landmark visibility** | Line of sight blocked by building footprints; towers and cathedral spires are visible over roofs within range; landmarks seen from <15 nodes are dropped | Narrow streets otherwise hide even Rundetårn (visible from 5 nodes); amusement rides (Tivoli) are not landmarks |

## Training interface (curriculum and HER)

With −1 per step and 0 only at the goal, a random agent almost never sees a success from a normal start
(median start is 32 hops from the goal), so learning needs a curriculum and/or Hindsight Experience Replay.
A random agent (300 episodes per row, 400 steps max) shows how the start distance controls the signal:

| Start distance from goal | Random agent reaches goal | Random agent touches any landmark |
|---|---|---|
| 1–2 hops | 55% | 56% |
| 3–5 hops | 30% | 35% |
| 6–10 hops | 10% | 18% |
| 11–20 hops | 2% | 13% |
| 21+ hops | 0% | 12% |

```python
env = CityNavEnv(max_goal_hops=2)                         # start close to the goal
env.set_curriculum(min_goal_hops=3, max_goal_hops=5)      # widen later; max_goal_hops=None removes the cap
obs, info = env.reset(seed=0, options={"goal": 3, "max_goal_hops": 8})   # per-episode override
```

HER (goals are landmark ids, the env only provides the hooks; the buffer lives with the agent):

```python
obs, r, term, trunc, info = env.step(a)
info["achieved_goal"], info["desired_goal"]       # landmark under the agent (-1 = none), episode goal
env.compute_reward(achieved, desired)             # sparse reward for any relabelled goal (vectorised)
env.relabel_goal(obs, new_goal)                   # obs with the goal one-hot replaced
from cogmap.agents.her import future_goals        # 'future' strategy: landmarks reached later in the episode
```

## Quick start (environment and RL code)

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; use bin/activate elsewhere (.venv\Scripts\Activate.ps1)
pip install -e .[dev]
pip3 install torch torchvision    # Windows; check https://pytorch.org/get-started/locally/ we use cuda 13.2
python scripts/fetch_extract.py   # one-off, ~50 MB
python scripts/demo_env.py        # builds Copenhagen (cached in data/), writes figures/
python scripts/make_gifs.py       # animated episodes
pytest
```

```python
from cogmap.env import CityNavEnv
env = CityNavEnv()                      # Copenhagen, 900 m radius
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```
## Running the RL code (step 6)
 
All commands are run from the repository root (the folder with `checkpoints/`, `data/` and `figures/`), with the
virtual environment from the quick start active. The scripts need `pandas`, `pyarrow` (parquet), `scikit-learn` and
`matplotlib` on top of the quick start install. Everything an experiment writes is grouped under its name `<exp>`
(for example `aux05_04rnd600k_curr_he`):
 
| What | Where |
|---|---|
| model weights | `checkpoints/<exp>/drqn_<step>.pt` (one file per saved version, old ones are never deleted) |
| evaluation figures | `figures/<exp>/eval_<step>/` |
| probe tables | `data/probe/<exp>.parquet` |
| route figures | `figures/routes/<exp>/` |
 
### 1. Train (`RL/dqn.py`)
 
The variant is chosen in the `DRQN(...)` call at the bottom of the file (`curriculum`, `her_k`, `rnd_coef`, `aux_coef`,
`seq_len`, `burn_in`, ...); the command line only says which experiment folder to use.
 
```bash
python RL/dqn.py --exp my_experiment                      # new run
python RL/dqn.py --exp my_experiment --resume             # continue from the latest checkpoint
python RL/dqn.py --exp my_experiment --step 600000        # continue from one specific version
python RL/dqn.py --exp my_experiment --list               # list the saved versions and exit
python RL/dqn.py --exp my_experiment --eval --step 600000 # evaluate a version and render the episodes
```
 
Other options: `--seed` (default 3), `--radius` (default 900 m), `--refresh` (rebuild the city graph).
Without `--step`, `--eval` loads the latest version.
 
### 2. Collect probe data (`RL/probe_data.py`)
 
Runs every trained model on the same 100 start positions, each one with the 5 difficulties (`near`, `mid_near`, `mid`,
`mid_far`, `far`), and saves the LSTM output `out*` with the true and the previous position at every step.
 
```bash
python RL/probe_data.py                                         # every folder in checkpoints/, latest version
python RL/probe_data.py --exps aux05_04rnd600k_curr_he nornd_curr_he --step 600000
python RL/probe_data.py --exps nornd_curr_he --n 100 --epsilon 0.05 --save-c --save-input --out data/probe
```
 
- `--save-c` also stores the hidden state `c*` (it was saved as c* instead of h*); `--save-input` the LSTM input `in*` (fc1 output).
- `--n` is the number of start positions (each is played with the 5 difficulties). `--epsilon`, `--seed` (default
  5000) and `--radius` must be the same for all models that are going to be compared.
- Existing files are skipped, so a run can be repeated safely. Use `--fmt csv` if `pyarrow` is not installed.
 
Control with an untrained network (random weights, one parquet per weight seed, no checkpoint needed):
 
```bash
python RL/probe_data.py --untrained --weight-seed 0 --out data/probe --save-c
```
 
```powershell
0..4 | ForEach-Object { python RL/probe_data.py --untrained --weight-seed $_ --out data/probe --save-c }   # PowerShell
```
 
```bash
for s in 0 1 2 3 4; do python RL/probe_data.py --untrained --weight-seed $s --out data/probe --save-c; done   # bash
```
 
### 3. Analyse the hidden states (`RL/analyze_probe.py`)
 
Ridge probe from the LSTM output to position (with 100 m blocks left out), previous-position probe, sRSA, controls
(constant guess, LSTM input, cell state) and, optionally, the Isomap figure.
 
```bash
python RL/analyze_probe.py "data/probe/*.parquet"                              # tables only
python RL/analyze_probe.py "data/probe/*.parquet" --summary data/probe/summary.csv
python RL/analyze_probe.py "data/probe/*.parquet" --isomap figures/isomap.png --summary data/probe/summary.csv
python RL/analyze_probe.py data/probe/nornd_curr_he.parquet --isomap figures/isomap_c.png --features c
```
 
- `--features out in c` chooses what the Isomap shows (LSTM output, LSTM input, hidden state); `in` and `c` need
  the files to have been saved with `--save-input` / `--save-c`.
- The Isomap uses one averaged point per (start node, node), ignoring the first `--min-step` steps (default 20).
  If it runs out of memory, add `--max-points 8000` (random subset after averaging).
 
### 4. Success rates (`RL/success_rates.py`)
 
Success rate and mean number of steps per model and difficulty, read from the probe parquet files.
 
```bash
python RL/success_rates.py "data/probe/*.parquet"
python RL/success_rates.py "data/probe/*.parquet" --csv data/probe/success.csv
```
 
The rate depends on the `--epsilon` used in `probe_data.py`: compare only models collected with the same one.
 
### 5. Route plots (`RL/route_plots.py`)
 
Takes the longest routes of the city, runs the agent from scratch until it reaches the goal, runs it again with the
final hidden state of the first run as initial memory, and plots the shortest path, the first run and the second run.
It also compares the second run against a control with an empty memory.
 
```bash
python RL/route_plots.py --exp aux05_04rnd600k_curr_he --step 600000
python RL/route_plots.py --exp aux05_04rnd600k_curr_he --routes 10 --min-hops 20 --epsilon 0.05 --repeats 5 --out figures/routes
```
 
Writes `route_XX.png`, `overview.png` and `routes.csv` (`first_steps`, `own_steps`, `fresh_steps`, `gain_vs_fresh`, ...)
into `figures/routes/<exp>/`. `--max-steps` (default 600) is the step limit of every episode; `--step` is the checkpoint
version.
 
### 6. Carry the memory to a second run (`RL/hidden_transfer.py`)
 
Same idea as the route plots over many start/goal pairs, without figures: for each pair it compares a fresh memory
(`fresh`), the final memory of the first run (`own`), only its `h` (`own_h`) and the memory of another route (`other`).
 
```bash
python RL/hidden_transfer.py --exp aux05_04rnd600k_curr_he --step 600000
python RL/hidden_transfer.py --exp aux05_04rnd600k_curr_he --n 30 --repeats 3 --epsilon 0.05 --levels near mid far
```
 
Writes one row per run to `data/transfer/<exp>.csv` and prints the paired differences against `fresh`.

> **Data source.** `python scripts/fetch_extract.py` downloads a 50 MB Copenhagen extract (BBBike, checksum
> verified) into `data/extracts/`; it is read locally with pyosmium, so no server is needed. Without the
> extract the code falls back to the public Overpass API, which is often at capacity, so that path fetches
> 3x3 small tiles and retries with backoff. A built snapshot of Copenhagen is committed in `data/`, so the demo
> and tests run offline; pass `--refresh` to `scripts/demo_env.py` to rebuild it.
