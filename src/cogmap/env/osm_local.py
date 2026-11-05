"""Read raw OSM data for the study area from a local .osm.pbf extract (no Overpass server needed).

Produces the same `RawCity` as the Overpass path in `osm.py`, so the rest of the pipeline is unchanged.
Get the extract with `python scripts/fetch_extract.py` (BBBike Copenhagen, ~50 MB).
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import networkx as nx
import osmium
import osmnx as ox
from osmnx import graph as oxgraph
import pandas as pd
from shapely import wkb
from shapely.geometry import box

from . import osm

EXTRACTS = osm.DATA_DIR / "extracts"
EXTRACT_URLS = {"copenhagen": "https://download.bbbike.org/osm/bbbike/Copenhagen/Copenhagen.osm.pbf"}

_CAR = set(osm._CAR.split("|"))
HIGHWAYS = {"car": _CAR, "cyclist": _CAR | {"living_street", "pedestrian", "service", "cycleway", "track"}}
_BAD_SERVICE = {"driveway", "parking_aisle", "emergency_access", "drive-through"}

_GREEN = {"leisure": {"park", "garden", "playground"},
          "landuse": {"grass", "recreation_ground", "village_green", "cemetery"},
          "natural": {"wood", "grassland"}}
_LANDMARK_TAGS = ["name", "amenity", "building", "tourism", "historic", "man_made", "artwork_type", "attraction"]


def extract_path(name: str) -> Path:
    return EXTRACTS / f"{name.title()}.osm.pbf"


def _is_water(t) -> bool:
    return t.get("natural") == "water" or t.get("waterway") in ("riverbank", "dock") or "water" in t


def _is_green(t) -> bool:
    return any(t.get(k) in v for k, v in _GREEN.items())


def _is_landmark(t) -> bool:
    return (t.get("amenity") == "place_of_worship" or t.get("building") in ("cathedral", "church", "chapel")
            or t.get("tourism") in ("attraction", "museum", "artwork") or "historic" in t
            or t.get("man_made") == "tower")


def _is_detail(t) -> bool:
    return (t.get("natural") in ("tree", "tree_row") or t.get("leisure") in ("pitch", "playground")
            or t.get("amenity") == "fountain")


def _is_street(t, profile) -> bool:
    return (t.get("highway") in HIGHWAYS[profile] and t.get("area") != "yes" and t.get("access") != "private"
            and not (t.get("highway") == "service" and t.get("service") in _BAD_SERVICE))


def load_raw_city_local(name: str, center, radius: float, profile: str) -> osm.RawCity:
    pbf = extract_path(name)
    if not pbf.exists():
        raise FileNotFoundError(f"{pbf} missing - run scripts/fetch_extract.py")
    west, south, east, north = ox.utils_geo.bbox_from_point(center, radius * 1.05)
    area = box(west, south, east, north)
    print(f"Reading {pbf.name} ({pbf.stat().st_size / 1e6:.0f} MB) for r={radius:.0f} m ...", flush=True)

    fab = osmium.geom.WKBFactory()
    node_hw: dict[int, dict] = {}
    way_elems, node_loc = [], {}
    rows = {k: [] for k in ("buildings", "water", "green", "landmarks", "paths", "details")}

    def add(layer, geom, tags, cols=None):
        if geom.intersects(area):
            rec = {"geometry": geom}
            for c in cols or ():
                rec[c] = tags.get(c)
            rows[layer].append(rec)

    fp = osmium.FileProcessor(pbf).with_locations().with_areas()
    for o in fp:
        t = o.tags
        if o.is_node():
            if "highway" in t:
                node_hw[o.id] = {"highway": t["highway"]}
            if len(t) and o.location.valid():
                g = wkb.loads(fab.create_point(o), hex=True)
                if not area.contains(g):
                    continue
                if _is_landmark(t):
                    add("landmarks", g, t, _LANDMARK_TAGS)
                if t.get("natural") == "tree" or t.get("amenity") == "fountain":
                    add("details", g, t, ["natural", "leisure", "amenity"])
        elif o.is_way():
            if _is_street(t, profile):
                try:
                    pts = [(n.ref, n.lat, n.lon) for n in o.nodes]
                except osmium.InvalidLocationError:
                    continue
                if any(west <= lon <= east and south <= lat <= north for _, lat, lon in pts):
                    way_elems.append({"type": "way", "id": o.id, "nodes": [r for r, _, _ in pts],
                                      "tags": {tag.k: tag.v for tag in t}})
                    for r, lat, lon in pts:
                        node_loc[r] = (lat, lon)
            if t.get("highway") in ("footway", "path", "steps", "bridleway") or t.get("natural") == "tree_row":
                try:
                    g = wkb.loads(fab.create_linestring(o), hex=True)
                except (RuntimeError, osmium.InvalidLocationError):
                    continue
                add("paths" if "highway" in t else "details", g, t, ["highway", "footway", "natural"])
        elif o.is_area():
            if not (len(t) and (_is_water(t) or _is_green(t) or "building" in t or _is_landmark(t) or _is_detail(t))):
                continue
            try:
                g = wkb.loads(fab.create_multipolygon(o), hex=True)
            except (RuntimeError, osmium.InvalidLocationError):
                continue
            if "building" in t:
                add("buildings", g, t)
            if _is_water(t):
                add("water", g, t)
            if _is_green(t):
                add("green", g, t)
            if _is_landmark(t):
                add("landmarks", g, t, _LANDMARK_TAGS)
            if t.get("leisure") in ("pitch", "playground") or t.get("amenity") == "fountain":
                add("details", g, t, ["natural", "leisure", "amenity"])

    # ---- street graph through osmnx's own builder, then the same simplify/project steps as the Overpass path
    node_elems = [{"type": "node", "id": r, "lat": lat, "lon": lon, "tags": node_hw.get(r, {})}
                  for r, (lat, lon) in node_loc.items()]
    G = oxgraph._create_graph([{"elements": node_elems + way_elems}], bidirectional=False)
    G = ox.truncate.truncate_graph_bbox(G, (west, south, east, north), truncate_by_edge=True)
    G = ox.project_graph(ox.simplify_graph(G))
    crs = G.graph["crs"]

    def gdf(layer, cols=()):
        if not rows[layer]:
            return gpd.GeoDataFrame(geometry=[], crs=crs)
        return gpd.GeoDataFrame(rows[layer], geometry="geometry", crs=4326).to_crs(crs)

    print({k: len(v) for k, v in rows.items()}, "streets:", G.number_of_nodes(), "nodes", flush=True)
    return osm.RawCity(name=name, center=center, radius=radius, graph=G, crs=crs,
                       buildings=gdf("buildings"), water=gdf("water"), green=gdf("green"),
                       landmarks=gdf("landmarks"), paths=gdf("paths"), details=gdf("details"))
