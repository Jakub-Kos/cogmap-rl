# cogmap-rl

**Can an RL agent form a human-like cognitive map?**

Authors: Jakub Kos, Iván Sánchez Gala · *AI in Games & Simulations*, ITU Copenhagen (Erasmus 2026)

We train an RL agent to navigate a real road network (OpenStreetMap, Copenhagen) using
only what a pedestrian could perceive: heading, street layout, landmarks in line of sight
and the surroundings. It **never sees its coordinates**. We then ask whether an internal map
of the city can be decoded from the agent's recurrent memory.

Full proposal: [docs/project_plan.pdf](docs/project_plan.pdf) · course requirements:
[docs/course_instructions.pdf](docs/course_instructions.pdf) · supervisor's reading:
[docs/papers/](docs/papers/README.md)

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

## Quick start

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

## Layout

```
src/cogmap/env/        OSM → graph pipeline, features, Gymnasium env, rendering   (Jakub)
src/cogmap/agents/     DRQN, recurrent SARSA, HER, novelty reward
third_party/pRNN/      Levenstein et al. code, unmodified (submodule, commit 316ac4cf)
paper/                 report (6–8 pages, double column)
docs/                  plan, course instructions, papers + notes
```

## Replication code (`third_party/pRNN`)

The sequential predictive learning code of Levenstein et al. (2024), from
[LevensteinLab/pRNN](https://github.com/LevensteinLab/pRNN), included **unmodified** as a git submodule pinned to commit
`316ac4cf`. Our changes live in our own files, not in theirs.

```bash
git clone --recurse-submodules <this repository>      # or, in an existing clone: git submodule update --init
pip install -e third_party/pRNN                      # installs their package `prnn`
```

## Plan

1. OSM-to-graph pipeline (nodes, edges, landmarks, line of sight) ← **in progress**
2. Node features, DRQN, first trained agent
3. Recurrent SARSA variant
4. HER and novelty reward
5. Landmark-based SLAM baseline
6. Figures, results, full draft
7. Revision and submission (21 Dec)
