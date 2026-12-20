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

> **Data source.** `python scripts/fetch_extract.py` downloads a 50 MB Copenhagen extract (BBBike, checksum
> verified) into `data/extracts/`; it is read locally with pyosmium, so no server is needed. Without the
> extract the code falls back to the public Overpass API, which is often at capacity, so that path fetches
> 3x3 small tiles and retries with backoff. A built snapshot of Copenhagen is committed in `data/`, so the demo
> and tests run offline; pass `--refresh` to `scripts/demo_env.py` to rebuild it.
