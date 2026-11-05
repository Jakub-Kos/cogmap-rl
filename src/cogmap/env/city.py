"""OSM -> navigation graph with per-node perceptual features.

Pipeline (see docs/project_plan.pdf, panels a-d):
  (a) raw OSM roads + building footprints
  (b) graph: intersections + street nodes every ~SPACING m along each road
  (c) perception at each node: line-of-sight to landmarks (blocked by buildings),
      surroundings (building / green / water density in a small buffer)
  (d) static node feature vector. Coordinates are stored for rendering and
      probing only; the agent never observes them.
"""
from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import unary_union
from shapely.strtree import STRtree

from .osm import DATA_DIR, RawCity, load_raw_city

SPACING = 36.0  # default metres between street nodes (see docs/project_plan.pdf)
CONSOLIDATE_M = 12.0  # merge OSM nodes of one junction closer than this

ROAD_CLASSES = ["pedestrian", "residential", "tertiary", "secondary", "primary"]  # ordinal 0..4
_HIGHWAY_TO_CLASS = {
    "footway": 0, "pedestrian": 0, "path": 0, "steps": 0, "cycleway": 0, "track": 0, "living_street": 0,
    "service": 1, "residential": 1, "unclassified": 1,
    "tertiary": 2, "tertiary_link": 2,
    "secondary": 3, "secondary_link": 3,
    "primary": 4, "primary_link": 4, "trunk": 4, "trunk_link": 4,
}

# landmark kind -> (priority, max visibility range in m)
LANDMARK_KINDS = {
    "tower": (0, 350), "cathedral": (1, 250), "castle": (2, 250), "church": (3, 180),
    "statue": (4, 100), "chapel": (5, 100), "museum": (6, 120), "attraction": (7, 120),
}


TALL_KINDS = {"tower", "cathedral"}  # visible over building footprints (skyline landmarks)
MIN_VISIBLE_NODES = 15                 # a landmark seen from fewer nodes is useless as a cue


@dataclass
class Landmark:
    name: str
    kind: str
    xy: tuple[float, float]
    node: int = -1
    max_range: float = 150.0
    geom: object = None


@dataclass
class CityGraph:
    name: str
    xy: np.ndarray                     # (n,2) metres, hidden from agent
    adj: list[list[int]]               # neighbours per node
    is_junction: np.ndarray            # (n,) bool
    static: dict[str, np.ndarray]      # per-node static features, see STATIC_FIELDS
    landmarks: list[Landmark]
    vis: np.ndarray                    # (n,L) bool line-of-sight
    lm_dist: np.ndarray                # (n,L) metres
    lm_bearing: np.ndarray             # (n,L) world bearing, rad clockwise from north
    buildings: object = None           # raw geometries for rendering
    water: object = None
    green: object = None
    roads: list = field(default_factory=list)
    road_class: list = field(default_factory=list)  # 0 cycle/ped .. 4 primary, parallel to roads
    paths: list = field(default_factory=list)        # footpaths inside parks (render only)
    trees: np.ndarray = None                         # (m,2) tree positions (render only)
    pitches: list = field(default_factory=list)      # polygons
    playgrounds: list = field(default_factory=list)  # polygons

    @property
    def n(self) -> int:
        return len(self.xy)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path) -> "CityGraph":
        with open(path, "rb") as f:
            return pickle.load(f)


STATIC_FIELDS = ["road_type", "lanes", "n_exits", "bridge", "dist_to_junction",
                 "building_density", "green", "water", "traffic_light"]


def _first(v):
    return v[0] if isinstance(v, list) else v


def _lanes(data) -> float:
    try:
        return float(_first(data.get("lanes")))
    except (TypeError, ValueError):
        return float("nan")


def bearing(a, b) -> float:
    """Compass bearing from a to b, radians clockwise from north."""
    return math.atan2(b[0] - a[0], b[1] - a[1])


# ---------------------------------------------------------------- landmarks
def _classify(row) -> str | None:
    g = lambda k: str(row.get(k, "") or "").lower()
    name = g("name")
    if g("building") == "cathedral" or "domkirke" in name:
        return "cathedral"
    if g("man_made") == "tower" or "tårn" in name or "tower" in name:
        return "tower"
    if g("historic") in {"castle", "palace"} or name.endswith("slot"):
        return "castle"
    if g("building") == "chapel" or "kapel" in name:
        return "chapel"
    if g("amenity") == "place_of_worship" or g("building") == "church" or "kirke" in name:
        return "church"
    if g("historic") in {"monument", "memorial"} or g("artwork_type") == "statue" or "statue" in name:
        return "statue"
    if g("tourism") == "museum":
        return "museum"
    if g("tourism") == "attraction":
        return "attraction"
    return None


def select_landmarks(raw: RawCity, n_landmarks: int, min_sep: float = 150.0) -> list[Landmark]:
    """Pick named, visually distinct landmarks, spread over the study area."""
    cands = []
    cx, cy = Point(*_center_xy(raw)).coords[0]
    for _, row in raw.landmarks.iterrows():
        name = row.get("name")
        if not isinstance(name, str) or row.geometry is None or row.geometry.is_empty:
            continue
        if isinstance(row.get("attraction"), str):  # amusement rides (Tivoli) are not landmarks
            continue
        kind = _classify(row)
        if kind is None:
            continue
        c = row.geometry.representative_point() if row.geometry.geom_type != "Point" else row.geometry
        if math.hypot(c.x - cx, c.y - cy) > raw.radius * 0.95:
            continue
        cands.append(Landmark(name, kind, (c.x, c.y), max_range=LANDMARK_KINDS[kind][1], geom=row.geometry))
    cands.sort(key=lambda l: (LANDMARK_KINDS[l.kind][0], -(l.geom.area if l.geom.geom_type != "Point" else 0)))
    chosen: list[Landmark] = []
    per_kind: dict[str, int] = {}
    for l in cands:
        if per_kind.get(l.kind, 0) >= 3:
            continue
        if any(math.dist(l.xy, c.xy) < min_sep for c in chosen):
            continue
        chosen.append(l)
        per_kind[l.kind] = per_kind.get(l.kind, 0) + 1
        if len(chosen) == n_landmarks:
            break
    return chosen


def _center_xy(raw: RawCity):
    import osmnx as ox
    from shapely.geometry import Point as P
    import geopandas as gpd
    p = gpd.GeoSeries([P(raw.center[1], raw.center[0])], crs=4326).to_crs(raw.crs).iloc[0]
    return p.x, p.y


# -------------------------------------------------------------------- graph
def build_city(name: str = "copenhagen", radius: float = 900, n_landmarks: int = 12,
               spacing: float = SPACING, refresh: bool = False) -> CityGraph:
    tag = "" if spacing == SPACING else f"_s{int(spacing)}"
    cache = DATA_DIR / f"{name}_{int(radius)}_L{n_landmarks}{tag}_city.pkl"
    if cache.exists() and not refresh:
        return CityGraph.load(cache)
    raw = load_raw_city(name, radius, refresh=refresh)
    city = _build(raw, n_landmarks, spacing)
    DATA_DIR.mkdir(exist_ok=True)
    city.save(cache)
    return city


def _build(raw: RawCity, n_landmarks: int, spacing: float = SPACING) -> CityGraph:
    import osmnx as ox

    cxy = _center_xy(raw)
    # OSM models one real junction as several nearby nodes (dual carriageways, slip roads,
    # crossings). Merge nodes closer than CONSOLIDATE_M so a junction is a single graph node.
    G = ox.consolidate_intersections(raw.graph, tolerance=CONSOLIDATE_M, rebuild_graph=True,
                                     dead_ends=True)
    G = ox.convert.to_undirected(G)

    # ---- (b) subdivide every edge into ~SPACING m hops
    xy: list[tuple[float, float]] = []
    junction: list[bool] = []
    edges: list[tuple[int, int, dict]] = []
    sig: list[float] = []
    osm_to_idx: dict[int, int] = {}

    def add(pt, is_j, signal=0.0) -> int:
        xy.append(pt); junction.append(is_j); sig.append(signal)
        return len(xy) - 1

    for u, d in G.nodes(data=True):
        osm_to_idx[u] = add((d["x"], d["y"]), G.degree(u) != 2, float(d.get("highway") == "traffic_signals"))

    roads, road_cls = [], []
    seen = set()
    for u, v, k, data in G.edges(keys=True, data=True):
        if u == v or (min(u, v), max(u, v), k) in seen:
            continue
        seen.add((min(u, v), max(u, v), k))
        geom = data.get("geometry") or LineString([(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])])
        # osmnx geometry runs u->v only for u<v sometimes; orient it explicitly
        if Point(geom.coords[0]).distance(Point(G.nodes[u]["x"], G.nodes[u]["y"])) > 1.0:
            geom = LineString(list(geom.coords)[::-1])
        hw = _first(data.get("highway", "residential"))
        attrs = dict(road=_HIGHWAY_TO_CLASS.get(hw, 1), lanes=_lanes(data),
                     bridge=float(str(_first(data.get("bridge", "no"))) not in ("no", "nan", "None")))
        roads.append(np.asarray(geom.coords))
        road_cls.append(attrs["road"])
        hops = max(1, round(geom.length / spacing))
        prev = osm_to_idx[u]
        for i in range(1, hops):
            p = geom.interpolate(i / hops, normalized=True)
            cur = add((p.x, p.y), False)
            edges.append((prev, cur, attrs)); prev = cur
        edges.append((prev, osm_to_idx[v], attrs))

    g = nx.Graph()
    g.add_nodes_from(range(len(xy)))
    for a, b, at in edges:
        g.add_edge(a, b, **at)
    # keep the largest connected component and re-index
    keep = sorted(max(nx.connected_components(g), key=len))
    g = nx.convert_node_labels_to_integers(g.subgraph(keep), ordering="sorted", label_attribute="old")
    old = [g.nodes[i]["old"] for i in range(g.number_of_nodes())]
    xy_a = np.array([xy[o] for o in old])
    junction_a = np.array([junction[o] for o in old]) & (np.array([g.degree(i) for i in range(len(old))]) != 2)
    n = len(old)
    adj = [sorted(g.neighbors(i)) for i in range(n)]

    # ---- (d) static features
    road = np.zeros(n); lanes = np.zeros(n); bridge = np.zeros(n)
    for i in range(n):
        es = [g.edges[i, j] for j in adj[i]]
        road[i] = max(e["road"] for e in es) / 4.0
        ls = [e["lanes"] for e in es if not math.isnan(e["lanes"])]
        lanes[i] = min(1.0, (np.mean(ls) if ls else {0: 1, 1: 2, 2: 2, 3: 2, 4: 3}[round(road[i] * 4)]) / 4.0)
        bridge[i] = max(e["bridge"] for e in es)
    n_exits = np.array([len(a) for a in adj]) / 6.0
    d2j = np.zeros(n)
    jn = [i for i in range(n) if junction_a[i]]
    if jn:
        lengths = nx.multi_source_dijkstra_path_length(g, jn, weight=lambda *_: 1)
        d2j = np.array([lengths.get(i, 0) for i in range(n)]) * spacing / 100.0

    # surroundings in a 50 m buffer
    bld_geoms = [x for x in raw.buildings.geometry if x is not None and not x.is_empty]
    bld_tree = STRtree(bld_geoms)
    water_u = unary_union(list(raw.water.geometry)) if len(raw.water) else None
    green_u = unary_union(list(raw.green.geometry)) if len(raw.green) else None
    dens = np.zeros(n); green = np.zeros(n); water = np.zeros(n)
    for i in range(n):
        buf = Point(*xy_a[i]).buffer(50.0)
        area = buf.area
        idx = bld_tree.query(buf)
        if len(idx):
            dens[i] = sum(bld_geoms[j].intersection(buf).area for j in idx) / area
        if green_u is not None:
            green[i] = green_u.intersection(buf).area / area
        if water_u is not None:
            water[i] = water_u.intersection(buf).area / area
    sig_a = np.array([sig[o] for o in old])

    # ---- (c) landmarks + line of sight
    lms = select_landmarks(raw, n_landmarks + 8)  # extra candidates, weakly visible ones are dropped below
    tree_idx = bld_tree
    L = len(lms)
    vis = np.zeros((n, L), bool); dist = np.zeros((n, L)); brg = np.zeros((n, L))
    for li, lm in enumerate(lms):
        lm.node = int(np.argmin(np.linalg.norm(xy_a - np.array(lm.xy), axis=1)))
        target = Point(*lm.xy)
        # the landmark's own building(s) must not block its own view
        own = {j for j in bld_tree.query(lm.geom.buffer(3.0)) if bld_geoms[j].intersects(lm.geom.buffer(3.0))}
        for i in range(n):
            dx, dy = lm.xy[0] - xy_a[i, 0], lm.xy[1] - xy_a[i, 1]
            d = math.hypot(dx, dy)
            dist[i, li] = d
            brg[i, li] = math.atan2(dx, dy)
            if d > lm.max_range:
                continue
            if lm.kind in TALL_KINDS:  # towers/spires rise above the roofs: only range limits them
                vis[i, li] = True
                continue
            seg = LineString([xy_a[i], lm.xy])
            blockers = [j for j in bld_tree.query(seg) if j not in own and bld_geoms[j].intersects(seg)]
            vis[i, li] = not blockers

    # keep landmarks that are actually seen from a reasonable part of the map
    order = [i for i in range(len(lms)) if vis[:, i].sum() >= MIN_VISIBLE_NODES][:n_landmarks]
    lms = [lms[i] for i in order]
    vis, dist, brg = vis[:, order], dist[:, order], brg[:, order]

    static = dict(road_type=road, lanes=lanes, n_exits=n_exits, bridge=bridge, dist_to_junction=d2j,
                  building_density=dens, green=green, water=water, traffic_light=sig_a)
    cx, cy = cxy
    off = np.array([cx, cy])
    paths, trees, pitches, playgrounds = _park_details(raw, green_u, off)
    return CityGraph(
        name=raw.name, xy=xy_a - np.array([cx, cy]), adj=adj, is_junction=junction_a, static=static,
        landmarks=[Landmark(l.name, l.kind, (l.xy[0] - cx, l.xy[1] - cy), l.node, l.max_range, _shift(l.geom, cx, cy)) for l in lms],
        vis=vis, lm_dist=dist, lm_bearing=brg,
        buildings=[_shift(b, cx, cy) for b in bld_geoms],
        water=_shift(water_u, cx, cy) if water_u is not None else None,
        green=_shift(green_u, cx, cy) if green_u is not None else None,
        roads=[r - off for r in roads], road_class=road_cls,
        paths=paths, trees=trees, pitches=pitches, playgrounds=playgrounds,
    )


def _lines(geom):
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "LineString":
        return [geom]
    return [g for g in getattr(geom, "geoms", []) if g.geom_type == "LineString"]


def _park_details(raw: RawCity, green_u, off):
    """Footpaths inside green areas, trees, pitches and playgrounds (all shifted to local metres)."""
    paths = []
    if green_u is not None and len(raw.paths):
        zone = green_u.buffer(3.0)
        for geom, fw in zip(raw.paths.geometry, raw.paths.get("footway", [None] * len(raw.paths))):
            if geom is None or fw in ("sidewalk", "crossing"):
                continue
            for ln in _lines(geom.intersection(zone)):
                paths.append(np.asarray(ln.coords) - off)
    trees, pitches, playgrounds = [], [], []
    for _, row in raw.details.iterrows():
        g = row.geometry
        if g is None or g.is_empty:
            continue
        if row.get("natural") == "tree" and g.geom_type == "Point":
            trees.append((g.x - off[0], g.y - off[1]))
        elif row.get("natural") == "tree_row":
            for ln in _lines(g):
                for d in np.arange(0, ln.length, 8.0):
                    q = ln.interpolate(d)
                    trees.append((q.x - off[0], q.y - off[1]))
        elif row.get("leisure") == "pitch":
            pitches.extend(_shift(x, *off) for x in (g.geoms if hasattr(g, "geoms") else [g]) if x.geom_type == "Polygon")
        elif row.get("leisure") == "playground":
            playgrounds.extend(_shift(x, *off) for x in (g.geoms if hasattr(g, "geoms") else [g]) if x.geom_type == "Polygon")
    return paths, np.array(trees).reshape(-1, 2), pitches, playgrounds


def _shift(geom, cx, cy):
    from shapely import affinity
    return affinity.translate(geom, -cx, -cy)
