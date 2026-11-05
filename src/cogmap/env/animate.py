"""Episode renderer: follow-camera map + the feature vector x_i the agent actually receives.

Right panel (decoded from the real observation vector, not from hidden state):
    cell shade = feature value (white = 0, dark grey = 1), feature name, current value.
    groups: heading, street, landmarks, surroundings, goal.
    footnote: what is *not* in x_i (position, GPS, goal direction).
"""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Rectangle

from .env import CityNavEnv, N_SECTORS
from .render import BG, draw_base

ROAD_NAMES = ["cycle / ped.", "residential", "tertiary", "secondary", "primary"]
YELLOW, RED, BLUE = "#ffbf00", "#d62728", "#1f77b4"


def _shade(v: float) -> str:
    return str(1.0 - 0.85 * float(np.clip(v, 0, 1)))


def _exit_names(mask: np.ndarray) -> str:
    names = []
    for s in np.flatnonzero(mask):
        n = "ahead" if s in (11, 0, 1) else "right" if s in (2, 3, 4) else "back" if s in (5, 6, 7) else "left"
        if n not in names:
            names.append(n)
    order = ["ahead", "right", "left", "back"]
    return ", ".join(sorted(names, key=order.index)) or "none"


def describe_obs(env: CityNavEnv, obs: np.ndarray):
    """Decode the flat observation into [(group, [(label, shade 0..1, text, dim)])]."""
    lay, o, i = env.obs_layout, {}, 0
    for k, n in lay.items():
        o[k] = obs[i:i + n]; i += n
    city = env.city
    sin, cos = o["heading"]
    road, lanes, n_ex, bridge, d2j = o["street"]
    bld, green, water, light = o["surroundings"]
    heading = [("sin θ", (sin + 1) / 2, f"{sin:+.2f}", False), ("cos θ", (cos + 1) / 2, f"{cos:+.2f}", False)]
    street = [("road type", road, ROAD_NAMES[int(round(road * 4))], False),
              ("lanes", lanes, f"{int(round(lanes * 4))}", False),
              ("exits", n_ex, _exit_names(o["exits"]), False),
              ("bridge", bridge, "yes" if bridge > 0.5 else "no", False),
              ("dist. to junction", d2j, "≥100 m" if d2j >= 1 else f"{d2j * 100:.0f} m", False)]
    lms = []
    for j, lm in enumerate(city.landmarks):
        vis, s, c, d = o["landmarks"][4 * j:4 * j + 4]
        name = lm.name if len(lm.name) <= 21 else lm.name[:20] + "…"
        if vis > 0.5:
            lms.append((f"{name}", 1.0 - d, f"{math.degrees(math.atan2(s, c)):+.0f}°, {d * lm.max_range:.0f} m", False))
        else:
            lms.append((f"{name}", 0.0, "not visible", True))
    surr = [("building density", bld, f"{bld:.2f}", False), ("green", green, f"{green:.2f}", False),
            ("water", water, f"{water:.2f}", False), ("traffic light", light, "yes" if light > 0.5 else "no", False)]
    goal = [("goal landmark", 1.0, city.landmarks[int(np.argmax(o["goal"]))].name, False)]
    return [("heading", heading), ("street", street), ("landmarks", lms), ("surroundings", surr), ("goal", goal)]


class EpisodeRenderer:
    def __init__(self, env: CityNavEnv, radius: float = 210, figsize=(12.5, 7.0), dpi=80, title=""):
        self.env, self.radius, self.title = env, radius, title
        city = env.city
        self.fig = plt.figure(figsize=figsize, dpi=dpi, facecolor="white")
        gs = self.fig.add_gridspec(1, 2, width_ratios=[1.5, 1], left=0.008, right=0.992, top=0.925, bottom=0.01,
                                   wspace=0.02)
        self.ax, self.pax = self.fig.add_subplot(gs[0]), self.fig.add_subplot(gs[1])
        self.fig.canvas.draw()
        bb = self.ax.get_position()
        self.ratio = (bb.width * figsize[0]) / (bb.height * figsize[1])
        pb = self.pax.get_position()
        self.pw, self.ph = pb.width * figsize[0], pb.height * figsize[1]  # panel size in inches (= data units)

        draw_base(self.ax, city, nodes=True, labels=True, tree_size=5, bounds=(-1, 1, -1, 1))
        gx, gy = city.xy[env.goal_node]
        self.ax.scatter(gx, gy, marker="X", s=170, c="k", ec="white", lw=1, zorder=9)
        self.ax.add_patch(Circle((gx, gy), 24, fc="none", ec="k", lw=1.3, ls=":", zorder=9))
        # mini overview map
        self.mini = self.ax.inset_axes([0.012, 0.012, 0.27, 0.27])
        self.mini.set_facecolor("white")
        self.mini.add_collection(LineCollection(city.roads, colors="#9a9a9a", linewidths=0.4))
        self.mini.scatter(gx, gy, marker="X", s=40, c="k", zorder=3)
        self.mini_agent = self.mini.scatter([0], [0], s=36, c=RED, ec="k", lw=0.5, zorder=4)
        m = 40
        self.mini.set_xlim(city.xy[:, 0].min() - m, city.xy[:, 0].max() + m)
        self.mini.set_ylim(city.xy[:, 1].min() - m, city.xy[:, 1].max() + m)
        self.mini.set_aspect("equal"); self.mini.set_xticks([]); self.mini.set_yticks([])
        self.header = self.fig.text(0.012, 0.955, "", fontsize=12, weight="bold", va="center")
        self.dyn: list = []

    # ---------------------------------------------------------------- panel
    def _panel(self, node, heading):
        env = self.env
        env.node, env.heading = node, heading
        groups = describe_obs(env, env._obs())
        ax, W, H = self.pax, self.pw, self.ph
        ax.clear(); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
        n_rows = sum(len(r) for _, r in groups)
        top, bottom, gap = H - 0.55, 0.5, 0.17
        rh = (top - bottom - gap * (len(groups) - 1)) / n_rows
        cs, x_cell, x_br = min(0.19, rh * 0.86), 1.0, 0.92
        ax.text(0.08, H - 0.28, "$x_i$", fontsize=15, weight="bold", va="center")
        ax.text(0.5, H - 0.28, f"feature vector at this node   (dim {env.observation_space.shape[0]})",
                fontsize=8, va="center", color="#555")
        y = top
        for name, rows in groups:
            y0 = y
            for label, v, text, dim in rows:
                yc = y - rh / 2
                ax.add_patch(Rectangle((x_cell, yc - cs / 2), cs, cs, fc=_shade(v), ec="#777", lw=0.6))
                ax.text(x_cell + cs + 0.1, yc, label, fontsize=8, va="center", color="#222")
                ax.text(W - 0.08, yc, text, fontsize=8, va="center", ha="right", color="#999" if dim else "#111",
                        weight="normal" if dim else "bold")
                y -= rh
            ax.plot([x_br + 0.05, x_br, x_br, x_br + 0.05], [y0 - 0.02, y0 - 0.02, y + 0.02, y + 0.02],
                    color="#444", lw=1)
            ax.text(x_br - 0.07, (y0 + y) / 2, name, fontsize=8, style="italic", ha="right", va="center")
            y -= gap
        ax.text(0.08, 0.2, "not in $x_i$: position, GPS, goal direction", fontsize=8, style="italic", color="#a33")

    # ------------------------------------------------------------------ map
    def draw(self, node, heading, pos, trail, status=""):
        env, city = self.env, self.env.city
        for a in self.dyn:
            a.remove()
        self.dyn = []
        self._panel(node, heading)
        x, y = pos
        r = self.radius
        self.ax.set_xlim(x - r * self.ratio, x + r * self.ratio); self.ax.set_ylim(y - r, y + r)
        add = self.dyn.append
        for s, v in env.exits().items():
            vx, vy = city.xy[v]
            add(self.ax.annotate("", (vx, vy), city.xy[node], zorder=7,
                                 arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2, shrinkA=0, shrinkB=0)))
        for i in np.flatnonzero(city.vis[node]):
            lm = city.landmarks[i]
            add(self.ax.plot([x, lm.xy[0]], [y, lm.xy[1]], "--", c=RED, lw=1.3, zorder=5)[0])
        if len(trail) > 1:
            t = np.asarray(trail)
            add(self.ax.plot(t[:, 0], t[:, 1], c=RED, lw=2.2, alpha=0.7, zorder=6)[0])
        c = Circle((x, y), 7, fc=YELLOW, ec="k", zorder=10); self.ax.add_patch(c); add(c)
        add(self.ax.annotate("", (x + 38 * math.sin(heading), y + 38 * math.cos(heading)), (x, y), zorder=10,
                             arrowprops=dict(arrowstyle="-|>", color="k", lw=2.5, shrinkA=0, shrinkB=0)))
        self.mini_agent.set_offsets([[x, y]])
        self.header.set_text(f"{self.title}   {status}   goal: {city.landmarks[env.goal].name}")


# ----------------------------------------------------------------- episodes
def run_policy(env: CityNavEnv, seed: int, policy: str, max_moves: int = 80):
    """Return the visited (node, heading) states of an episode. policy: 'oracle' | 'random'."""
    env.reset(seed=seed)
    hops = env._hops_from(env.goal_node)
    states = [(env.node, env.heading)]
    rng = np.random.default_rng(seed)
    done = False
    while not done and len(states) <= max_moves:
        ex = env.exits()
        if policy == "oracle":
            a = min(ex, key=lambda s: hops[ex[s]])
        else:  # random walk over the exits that exist
            a = int(rng.choice(list(ex)))
        _, _, done, _, _ = env.step(a)
        states.append((env.node, env.heading))
    return states, done


def find_episode(env: CityNavEnv, lo=22, hi=40, min_cue_nodes=10):
    """First seed whose shortest trip has a nice length and passes several landmark views."""
    for seed in range(200):
        env.reset(seed=seed)
        n = env.shortest
        if not lo <= n <= hi:
            continue
        states, done = run_policy(env, seed, "oracle")
        if done and sum(env.city.vis[nd].any() for nd, _ in states) >= min_cue_nodes:
            return seed
    return 0


def save_gif(env: CityNavEnv, states, path, title="", fps=8, sub=3, done=False, radius=210, dpi=72):
    city = env.city
    saved = (env.node, env.heading)
    r = EpisodeRenderer(env, radius=radius, dpi=dpi, title=title)
    frames = [(0, 0, 1.0)] * 4  # hold on the start
    for i in range(1, len(states)):
        frames += [(i, k, k / sub) for k in range(1, sub + 1)]
    frames += [(len(states) - 1, sub, 1.0)] * 8  # hold on the end
    xy = [city.xy[n] for n, _ in states]

    def update(f):
        i, k, t = frames[f]
        pos = xy[i] if i == 0 else xy[i - 1] * (1 - t) + xy[i] * t
        node, heading = states[i] if (i == 0 or k == sub) else states[i - 1]
        trail = xy[:i] + [pos] if i else [pos]
        end = f >= len(frames) - 8 and done
        r.draw(node, heading, pos, trail, status="GOAL REACHED" if end else f"step {max(i - (k < sub), 0)}")
        return []

    anim = FuncAnimation(r.fig, update, frames=len(frames), blit=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(r.fig)
    env.node, env.heading = saved
