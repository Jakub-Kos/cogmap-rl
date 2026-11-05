"""Matplotlib figures for the environment (city overview, perception, episodes)."""
from __future__ import annotations

import numpy as np
from matplotlib.collections import LineCollection, PatchCollection
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path

from .city import CityGraph
from .env import CityNavEnv

KIND_STYLE = {  # kind -> (marker, colour)
    "tower": ("^", "#d62728"), "cathedral": ("P", "#9467bd"), "castle": ("s", "#8c564b"),
    "church": ("P", "#e377c2"), "statue": ("*", "#ff7f0e"), "chapel": ("P", "#bcbd22"),
    "museum": ("D", "#17becf"), "attraction": ("o", "#2ca02c"),
}
BG, BLD, WATER, GREEN = "#f2efe9", "#d4cfc6", "#a9cdea", "#cfe8c3"
PARK_EDGE, PATH_COL, TREE_COL = "#b6d3a8", "#e4d8bd", "#6fa45f"
PITCH, PLAYGROUND = "#b9e0a8", "#f1d9a5"
ROAD_LW = {0: 1.2, 1: 1.8, 2: 2.3, 3: 2.9, 4: 3.5}  # by road class: cycle/ped .. primary


def _polys(geom):
    if geom is None:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return [g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon"]


def _patch(poly, **kw):
    """Polygon incl. holes (islands in water, courtyards in buildings)."""
    rings = [np.asarray(poly.exterior.coords)] + [np.asarray(r.coords) for r in poly.interiors]
    verts = np.concatenate(rings)
    codes = np.concatenate([[Path.MOVETO] + [Path.LINETO] * (len(r) - 2) + [Path.CLOSEPOLY] for r in rings])
    return PathPatch(Path(verts, codes), **kw)


def _fill(ax, polys, fc, ec="none", lw=0.5, z=1):
    patches = [_patch(p) for g in polys for p in _polys(g)]
    if patches:
        ax.add_collection(PatchCollection(patches, fc=fc, ec=ec, lw=lw, zorder=z))


def draw_base(ax, city: CityGraph, bounds=None, nodes=True, labels=True, tree_size=1.5, landmarks=True):
    ax.set_facecolor(BG)
    _fill(ax, [city.water], WATER, z=1)
    _fill(ax, [city.green], GREEN, ec=PARK_EDGE, z=1.2)
    _fill(ax, city.pitches, PITCH, ec="#8fbf7f", z=1.4)
    _fill(ax, city.playgrounds, PLAYGROUND, ec="#d8b878", z=1.4)
    _fill(ax, city.buildings, BLD, z=2)
    if city.paths:  # footpaths inside parks
        ax.add_collection(LineCollection(city.paths, colors=PATH_COL, linewidths=0.9, zorder=2.5))
    if city.trees is not None and len(city.trees):
        ax.scatter(*city.trees.T, s=tree_size, c=TREE_COL, alpha=0.8, lw=0, zorder=2.6)
    for cls in sorted(set(city.road_class)):
        segs = [r for r, c in zip(city.roads, city.road_class) if c == cls]
        ax.add_collection(LineCollection(segs, colors="white", linewidths=ROAD_LW[cls], capstyle="round", zorder=3))
    if nodes:
        j = city.is_junction
        ax.scatter(*city.xy[~j].T, s=3, c="#888", zorder=4)
        ax.scatter(*city.xy[j].T, s=9, c="#222", zorder=4)
    if landmarks:
        for lm in city.landmarks:
            m, c = KIND_STYLE[lm.kind]
            ax.scatter(*lm.xy, marker=m, s=110, c=c, ec="k", lw=0.7, zorder=6)
            if labels:
                ax.annotate(lm.name, lm.xy, xytext=(5, 5), textcoords="offset points", fontsize=7, zorder=7,
                            bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.8))
    ax.set_aspect("equal")
    if bounds is None:  # frame the graph, not the (huge) water polygons
        m = 60
        bounds = (city.xy[:, 0].min() - m, city.xy[:, 0].max() + m, city.xy[:, 1].min() - m, city.xy[:, 1].max() + m)
    ax.set_xlim(bounds[0], bounds[1]); ax.set_ylim(bounds[2], bounds[3])
    ax.set_xticks([]); ax.set_yticks([])


def city_overview(city: CityGraph, path):
    fig, ax = plt.subplots(figsize=(10, 10))
    draw_base(ax, city)
    ax.set_title(f"{city.name.title()}: {city.n} graph nodes, {len(city.landmarks)} landmarks "
                 f"(dots: street nodes ~36 m apart, bold: junctions)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def perception(env: CityNavEnv, path, radius=230):
    """What the agent perceives at its current node, next to the feature vector it is given."""
    from .animate import EpisodeRenderer
    r = EpisodeRenderer(env, radius=radius)
    r.draw(env.node, env.heading, tuple(env.position), trail=[env.node])
    r.fig.savefig(path, dpi=110)
    plt.close(r.fig)


def episode(env: CityNavEnv, path, title="", extra_path=None):
    city = env.city
    p = city.xy[env.path]
    fig, ax = plt.subplots(figsize=(10, 10))
    draw_base(ax, city, nodes=False, labels=False)
    if extra_path is not None:
        q = city.xy[extra_path]
        ax.plot(q[:, 0], q[:, 1], c="#2ca02c", lw=3, zorder=5, label=f"shortest path ({len(q) - 1} steps)")
    ax.plot(p[:, 0], p[:, 1], c="#d62728", lw=1.5, alpha=0.85, zorder=6, label=f"agent ({len(p) - 1} moves)")
    ax.scatter(*p[0], c="#ffbf00", s=120, ec="k", zorder=8, label="start")
    g = city.landmarks[env.goal]
    ax.scatter(*city.xy[env.goal_node], marker="X", c="k", s=160, zorder=8, label=f"goal: {g.name}")
    ax.legend(loc="lower right"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
