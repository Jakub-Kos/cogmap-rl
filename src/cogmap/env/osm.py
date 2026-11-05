"""Download (and cache) raw OpenStreetMap data for a study area.

Everything is projected to a local metric CRS (UTM) so distances are in metres.
"""
from __future__ import annotations

import pickle
import random
import time
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import networkx as nx
import pandas as pd
import osmnx as ox
ox.settings.requests_timeout = 240
ox.settings.use_cache = True  # HTTP responses are cached in ./cache, so retries/refreshes are cheap
ox.settings.overpass_rate_limit = False  # skip the slot-status pause; _retry handles busy servers

DATA_DIR = Path(__file__).resolve().parents[3] / "data"

# name -> (lat, lon) of the centre of the study area
CITIES = {
    "copenhagen": (55.6786, 12.5736),  # Indre By, between Radhuspladsen and Strøget
}

LANDMARK_TAGS = {
    "amenity": ["place_of_worship"],
    "building": ["cathedral", "church", "chapel"],
    "tourism": ["attraction", "museum", "artwork"],
    "historic": True,
    "man_made": ["tower"],
}
GREEN_TAGS = {
    "leisure": ["park", "garden", "playground"],
    "landuse": ["grass", "recreation_ground", "village_green", "cemetery"],
    "natural": ["wood", "grassland"],
}
WATER_TAGS = {"natural": ["water"], "waterway": ["riverbank", "dock"], "water": True}


# Network profiles (what kind of traveller the agent is):
#   car        - motor roads only
#   pedestrian - everything walkable, incl. footpaths and sidewalks (dense, doubled streets)
#   cyclist    - roads + pedestrian streets + service roads + cycle tracks, but no footpaths   <- used
_CAR = ("primary|primary_link|secondary|secondary_link|tertiary|tertiary_link|residential|unclassified|"
        "trunk|trunk_link")
STREET_FILTERS = {
    "car": f'["highway"~"^({_CAR})$"]["area"!~"yes"]["access"!~"private"]',
    "cyclist": (f'["highway"~"^({_CAR}|living_street|pedestrian|service|cycleway|track)$"]["area"!~"yes"]'
                '["access"!~"private"]["service"!~"driveway|parking_aisle|emergency_access|drive-through"]'),
}
PROFILE = "cyclist"

# Park detail, for rendering and (later) features: footpaths, trees, pitches, playgrounds, fountains
PATH_TAGS = {"highway": ["footway", "path", "steps", "bridleway"]}
DETAIL_TAGS = {"natural": ["tree", "tree_row"], "leisure": ["pitch", "playground"], "amenity": ["fountain"]}


def _retry(fn, *args, tries=40, **kw):
    """The public Overpass server is often at capacity (HTTP 429/502/503/504) or drops connections.
    Retry transient failures with jittered exponential backoff (capped at 90 s) for a long time;
    only "no matching features" and genuine query errors (HTTP 400) are not retried."""
    for i in range(tries):
        try:
            return fn(*args, **kw)
        except ox._errors.InsufficientResponseError:
            raise
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if "400 Bad Request" in msg:  # our query is wrong - retrying will not help
                raise
            wait = min(10 * 1.6 ** i, 90) * random.uniform(0.7, 1.3)
            print(f"    Overpass busy ({msg[:48]!r}), retry {i + 1}/{tries} in {wait:.0f}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("Overpass API unavailable - run again, finished tiles are kept")


def _tile_cached(kind, tile, fetch):
    """Persist every finished tile so a crash / giving up / rerun never repeats completed work."""
    d = DATA_DIR / "tiles"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{kind}_{'_'.join(f'{x:.5f}' for x in tile)}.pkl"
    if f.exists():
        with open(f, "rb") as fh:
            return pickle.load(fh)
    out = fetch()
    with open(f, "wb") as fh:
        pickle.dump(out, fh)
    return out


@dataclass
class RawCity:
    name: str
    center: tuple[float, float]
    radius: float
    graph: object  # projected osmnx MultiDiGraph
    buildings: gpd.GeoDataFrame
    water: gpd.GeoDataFrame
    green: gpd.GeoDataFrame
    landmarks: gpd.GeoDataFrame
    paths: gpd.GeoDataFrame
    details: gpd.GeoDataFrame
    crs: object


TILES = 3  # the study area is fetched as TILES x TILES small requests, then merged


def _tiles(bbox, n=TILES):
    west, south, east, north = bbox
    dx, dy = (east - west) / n, (north - south) / n
    return [(west + i * dx, south + j * dy, west + (i + 1) * dx, south + (j + 1) * dy)
            for j in range(n) for i in range(n)]


def _fetch_features(kind, tiles, tags) -> gpd.GeoDataFrame:
    parts = []
    for k, t in enumerate(tiles):
        def fetch(t=t):
            try:
                return _retry(ox.features_from_bbox, bbox=t, tags=tags)
            except ox._errors.InsufficientResponseError:  # nothing matches in this tile
                return None
        part = _tile_cached(kind, t, fetch)
        if part is not None:
            parts.append(part)
        print(f"    tile {k + 1}/{len(tiles)} ok", flush=True)
    if not parts:
        return gpd.GeoDataFrame(geometry=[], crs=4326)
    gdf = pd.concat(parts)
    return gdf[~gdf.index.duplicated()]  # objects crossing tile borders appear in several tiles


def _fetch_graph(tiles, profile=PROFILE):
    graphs = []
    for k, t in enumerate(tiles):
        graphs.append(_tile_cached(f"streets_{profile}", t, lambda t=t: _retry(
            ox.graph_from_bbox, t, custom_filter=STREET_FILTERS[profile], simplify=False,
            truncate_by_edge=True, retain_all=True)))
        print(f"    tile {k + 1}/{len(tiles)} ok", flush=True)
    G = nx.compose_all(graphs)
    return ox.simplify_graph(G)  # simplify once, on the merged graph, so tile borders leave no artefacts


def load_raw_city(name: str = "copenhagen", radius: float = 900, network_type: str = PROFILE,
                  refresh: bool = False, source: str = "auto") -> RawCity:
    """source: 'local' (.osm.pbf extract in data/extracts), 'overpass' (public API, often overloaded)
    or 'auto' (local if the extract exists, else Overpass)."""
    center = CITIES[name]
    cache = DATA_DIR / f"{name}_{int(radius)}_{network_type}_raw.pkl"
    if cache.exists() and not refresh:
        with open(cache, "rb") as f:
            return pickle.load(f)

    from . import osm_local  # imported here: osm_local itself imports this module
    if source == "local" or (source == "auto" and osm_local.extract_path(name).exists()):
        raw = osm_local.load_raw_city_local(name, center, radius, network_type)
        DATA_DIR.mkdir(exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump(raw, f)
        return raw

    print(f"Downloading OSM data for {name} (r={radius} m) in {TILES}x{TILES} tiles - cached afterwards")
    # Query slightly larger than we need so edges at the border are complete.
    tiles = _tiles(ox.utils_geo.bbox_from_point(center, radius * 1.05))
    print("  street network", flush=True)
    G = ox.project_graph(_fetch_graph(tiles, network_type))
    crs = G.graph["crs"]
    feats = {}
    for key, tags in (("landmarks", LANDMARK_TAGS), ("water", WATER_TAGS), ("green", GREEN_TAGS),
                      ("paths", PATH_TAGS), ("details", DETAIL_TAGS), ("buildings", {"building": True})):
        print(f"  {key}", flush=True)
        gdf = _fetch_features(key, tiles, tags)
        feats[key] = gdf.to_crs(crs)
    raw = RawCity(name=name, center=center, radius=radius, graph=G, crs=crs, **feats)
    DATA_DIR.mkdir(exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(raw, f)
    return raw
