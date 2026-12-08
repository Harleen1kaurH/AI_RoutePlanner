"""Phase 7: demo app.

Owner: UI person

Run:  streamlit run app/streamlit_app.py
Settings: app/app_config.py (demo trips, path names and colours, ...) and
          .streamlit/config.toml (colours and fonts).

What the page does - 
  - A switch in the sidebar sets what a click on the map does:
      "Picks start / end": 1st click = start, 2nd = end, 3rd = a new trip;
      "Adds an incident":  a fake incident at the nearest corner, and the paths
                           that avoid incidents re-route around it ("Reset
                           incidents" undoes it).
    Or pick a ready-made demo trip.
  - The team's three paths are drawn: Shortest, Fewest past incidents and
    Best lit (routing.user_routes), with a table and one sentence per path.

Process - every time the user clicks or presses a button,
this whole file runs again from the top. What this visitor has chosen (start,
end, their street names, the click mode) lives in st.session_state, which survives re-runs.
Anything slow (the street graph) is loaded once with @st.cache_resource and shared.

The whole study area is loaded (about 104,000 intersections).
"""

from __future__ import annotations

import ast
import pickle
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import folium
import geopandas as gpd
import networkx as nx
import pandas as pd
import streamlit as st
from pyproj import Transformer
from shapely import STRtree
from shapely.geometry import LineString, Point
from streamlit_folium import st_folium

from saferoutes import config, evaluation, routing, street_graph
from saferoutes.routing import Route, Weights

from app_config import (   # the page's settings (app/app_config.py)
    PathName, GRAPH_CACHE, MAP_START_CENTRE, MAP_START_ZOOM, PRESET_TRIPS, NO_PRESET,
    CLICK_MODES, CORNER_NAME_M, STREET_CORNER_M, STREET_NEAR_M, NAMED_ROAD_TYPES,
    INCIDENTS_PER_CLICK, PATH_STYLE,
    PATH_WIDTH, MAP_HEIGHT_PX, TILE_FILTER, APP_NAME, EYEBROW, BACKGROUND_URL, GOLD,
)


@dataclass
class DemoData:
    """Everything the page needs, loaded once."""

    G: nx.MultiDiGraph                 # street graph with all safety numbers
    has_model: bool                    # True when the ML risk is on the streets (model_risk_score)
    model_note: str = ""               # why the ML risk is off, shown on the page

    # Fake incidents. Kept here, not in st.session_state, because
    # they change the shared graph: if the page is refreshed mid-demo, the
    # graph still has them, so the list and the undo values must survive too.
    incidents: list[int] = field(default_factory=list)   # intersections, in the order added
    saved_edges: dict[tuple[int, int, int], dict[str, float]] = field(default_factory=dict)
    #   (u, v, key) of a changed street -> its crime numbers before any incident


# ---------------------------------------------------------------------------
# 1. Loading

@st.cache_resource(show_spinner="Loading the Ottawa street map (about 25 seconds the first time)...")
def load_resources() -> DemoData:
    """Load the graph and put the ML risk on its streets, once.

    @st.cache_resource means this runs only on the first visit; every re-run
    after that gets the same DemoData back instantly.
    """
    G = _load_graph(config.STREET_GRAPH_DEMO, GRAPH_CACHE)

    # Safety check: the demo must use the graph built for DEMO_CUTOFF, not the evaluation one.
    if G.graph.get("crime_cutoff") != str(config.DEMO_CUTOFF):
        raise ValueError(
            f"{config.STREET_GRAPH_DEMO.name} has crime cut-off {G.graph.get('crime_cutoff')}, "
            f"expected {config.DEMO_CUTOFF}. Re-run 'python scripts/02_build_graph.py'."
        )

    # The user paths use the ML risk (config.USER_CRIME_SOURCE). It is read
    # with the team's read_node_table. If the file is missing or doesn't fit, the app still runs, user_routes
    # falls back to past crime counts, and the sidebar shows why.
    try:
        node_risk = street_graph.read_node_table(config.NODE_RISK_DEMO, G)
        routing.attach_model_risk(G, node_risk)   # adds model_risk_score to every street
    except (FileNotFoundError, ValueError, KeyError) as error:
        return DemoData(G=G, has_model=False,
                        model_note=f"ML risk not loaded, so the paths use past crime counts. ({error})")
    return DemoData(G=G, has_model=True)


def _load_graph(graphml_path: Path, cache_path: Path) -> nx.MultiDiGraph:
    """Read the graph from the fast copy if it's up to date, else from GraphML.
    """
    if not graphml_path.exists():
        raise FileNotFoundError(
            f"{graphml_path} not found. Run 'python scripts/02_build_graph.py' first."
        )

    if cache_path.exists() and cache_path.stat().st_mtime >= graphml_path.stat().st_mtime:
        with open(cache_path, "rb") as file:
            return pickle.load(file)            #  A pickle is Python's own binary format and loads in seconds 

    G = street_graph.load_graph(graphml_path)   # Phase 2's loader: restores number types
    with open(cache_path, "wb") as file:
        pickle.dump(G, file, protocol=pickle.HIGHEST_PROTOCOL)
    return G


# ---------------------------------------------------------------------------
# Coordinates: convert latitude/longitude to metres

# always_xy=True means "x first": (longitude, latitude) and (x, y).
_LATLON_TO_METRES = Transformer.from_crs(config.CRS_LATLON, config.CRS_METRES, always_xy=True)
_METRES_TO_LATLON = Transformer.from_crs(config.CRS_METRES, config.CRS_LATLON, always_xy=True)


def to_metres(lat: float, lon: float) -> tuple[float, float]:
    """Map point (lat, lon) -> graph point (x, y) in config.CRS_METRES."""
    x, y = _LATLON_TO_METRES.transform(lon, lat)
    return x, y


def to_latlon(x: float, y: float) -> tuple[float, float]:
    """Graph point (x, y) in metres -> map point (lat, lon)."""
    lon, lat = _METRES_TO_LATLON.transform(x, y)
    return lat, lon


def snap_to_node(G: nx.MultiDiGraph, lat: float, lon: float) -> int:
    """The start/end intersection for a map point, using the team's
    routing.nearest_node: a corner within 15 m, otherwise the nearer end of
    the nearest street. Raises ValueError if the point is farther than
    config.ROUTE_SNAP_MAX_M (200 m) from every street (outside the map)."""
    node, _distance_m = routing.nearest_node(G, *to_metres(lat, lon))
    return node


# ---------------------------------------------------------------------------
# 2. Page state (what survives a re-run)

# What this visitor's page remembers between re-runs, and its starting value.
STATE_DEFAULTS: dict[str, object] = {
    "start": None,        # start intersection (node id), None until chosen
    "end": None,          # end intersection (node id), None until chosen
    "last_click": None,   # (lat, lon) of the click already handled
    "start_label": None,  # where the start is, e.g. "Bank Street & Somerset Street West"
    "end_label": None,    # same for the end
    "mode": "pick",       # what a map click does: "pick" start/end, or "incident"
}


def init_state() -> None:
    """Put the starting values into st.session_state on the first run.

    Later runs skip keys that already exist, so the user's start and end
    are kept when the file re-runs after a click.
    """
    for key, value in STATE_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def current_trip() -> tuple[int, int] | None:
    """(start node, end node) if both are chosen, else None."""
    start, end = st.session_state["start"], st.session_state["end"]
    if start is None or end is None:
        return None
    return start, end


# ---------------------------------------------------------------------------
# 3. Demo trips 

def preset_trip_picker(G: nx.MultiDiGraph) -> None:
    """Sidebar dropdown of ready-made demo trips. Picking one sets the start
    and end in st.session_state."""
    # A start/end picked on the map asked for the dropdown to go back to
    # "None" (see pick_points). A widget's value can only be changed BEFORE it
    # is drawn, and the map is handled after the sidebar, so it's done here.
    if st.session_state.pop("clear_preset", False):
        st.session_state["preset"] = NO_PRESET

    st.sidebar.selectbox(
        ":material/map: Demo trip",
        [NO_PRESET, *PRESET_TRIPS],
        key="preset",
        filter_mode=None,             # a plain list: no typing in the box
        on_change=_apply_preset,      # runs only when the choice changes
        args=(G,),
    )


def _apply_preset(G: nx.MultiDiGraph) -> None:
    """Dropdown callback: snap the chosen trip's two places to intersections,
    and show their names in the sidebar."""
    choice = st.session_state["preset"]
    if choice == NO_PRESET:
        return                         # keep the current trip
    (start_lat, start_lon), (end_lat, end_lon) = PRESET_TRIPS[choice]
    st.session_state["start"] = snap_to_node(G, start_lat, start_lon)
    st.session_state["end"] = snap_to_node(G, end_lat, end_lon)
    start_name, end_name = choice.split(" → ")
    st.session_state["start_label"], st.session_state["end_label"] = start_name, end_name


# ---------------------------------------------------------------------------
# 4. Clicking on the map: picking the start and the end

TOO_FAR_MESSAGE: str = (
    f"No street within {config.ROUTE_SNAP_MAX_M:.0f} m of that click. Click closer to a street."
)


def snap_point(G: nx.MultiDiGraph, lat: float, lon: float) -> int | None:
    """The intersection for a clicked point, or None if it's outside the map
    (farther than config.ROUTE_SNAP_MAX_M from every street)."""
    try:
        return snap_to_node(G, lat, lon)
    except ValueError:
        return None


def pick_points(G: nx.MultiDiGraph, lat: float, lon: float) -> str | None:
    """A click in "Picks start / end" mode: 1st click = start, 2nd = end,
    3rd = a new start (the old trip is cleared). Each point is snapped to the
    nearest intersection with the team's routing.nearest_node and named after
    its street(s) for the sidebar.

    Returns a short message if the click was not used, else None.
    """
    node = snap_point(G, lat, lon)
    if node is None:
        return TOO_FAR_MESSAGE

    state = st.session_state
    if state["start"] is None or state["end"] is not None:
        # No trip yet, or a full trip already: this click starts a new trip.
        state["start"], state["start_label"] = node, street_label(G, node)
        state["end"] = state["end_label"] = None
    elif node == state["start"]:
        return "That's the start point. Click somewhere else for the end."
    else:
        state["end"], state["end_label"] = node, street_label(G, node)

    # The trip is the user's own now, not a demo trip: the dropdown goes back
    # to "None" at the start of the next run (see preset_trip_picker).
    state["clear_preset"] = True
    return None


def street_label(G: nx.MultiDiGraph, node: int) -> str:
    """A name for an intersection, for the sidebar: "Bank St & Somerset St"
    at a known corner, "Castlefrank Road & Katimavik Road" where two named
    roads meet, "near Lees Avenue" a little farther away.
    """
    point = Point(G.nodes[node]["x"], G.nodes[node]["y"])

    corner_names, corner_tree = _corner_names()
    corners = sorted((corner_tree.geometries[i].distance(point), corner_names[i])
                     for i in corner_tree.query(point, predicate="dwithin", distance=STREET_NEAR_M))
    if corners and corners[0][0] <= CORNER_NAME_M:
        return corners[0][1]

    road_names, road_tree = _named_roads(G)
    roads = sorted((road_tree.geometries[i].distance(point), road_names[i])
                   for i in road_tree.query(point, predicate="dwithin", distance=STREET_NEAR_M))
    close: list[str] = []                  # different road names within STREET_CORNER_M
    for distance, name in roads:
        if distance > STREET_CORNER_M or len(close) == 2:
            break
        if name not in close:
            close.append(name)
    if len(close) == 2:
        return " & ".join(close)

    nearest = min(corners[:1] + roads[:1], default=None)
    if nearest is not None:
        return "near " + nearest[1]
    return "a point on the map"


@st.cache_resource(show_spinner=False)
def _corner_names() -> tuple[list[str], STRtree]:
    """The City's corner names with their positions, from the "intersection"
    column of Phase 1's crime_clean.parquet (only the names and positions are
    used). "BANK ST, SOMERSET ST" becomes "Bank St & Somerset St"; entries that
    describe a spot along a street ("RIDEAU ST, 88 W OF WILLIAM ST") are left
    out. Built once and kept; empty if the file is missing."""
    try:
        table = gpd.read_parquet(config.CRIME_CLEAN, columns=["intersection", "geometry"])
    except (FileNotFoundError, OSError, ValueError):
        return [], STRtree([])
    table = table.dropna(subset=["intersection"]).drop_duplicates("intersection")
    names: list[str] = []
    points: list[Point] = []
    for raw, point in zip(table["intersection"], table.geometry):
        parts = [part.strip() for part in raw.split(",")]
        if len(parts) != 2 or any(ch.isdigit() for ch in raw) or not all(parts):
            continue
        names.append(" & ".join(part.title() for part in parts))
        points.append(point)
    return names, STRtree(points)


@st.cache_resource(show_spinner=False)
def _named_roads(_G: nx.MultiDiGraph) -> tuple[list[str], STRtree]:
    """Every named road (NAMED_ROAD_TYPES) as a line in metres, with a spatial
    index for "which roads are near this point". Built once (a few seconds)
    and kept. (The leading _ tells Streamlit not to try to hash the graph.)

    A road can carry several names, stored as a list, or as a list written out
    as text ("['A', 'B']") after the graph's round trip through GraphML.
    """
    G = _G
    names: list[str] = []
    lines: list[LineString] = []
    for u, v, edge in G.edges(data=True):
        value = edge.get("name")
        if not value or edge.get("street_type") not in NAMED_ROAD_TYPES:
            continue
        if isinstance(value, str) and value.startswith("["):
            try:
                value = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                pass
        name = value[0] if isinstance(value, list) and value else value
        if not isinstance(name, str) or not name.strip():
            continue
        line = edge.get("geometry") or LineString(
            [(G.nodes[u]["x"], G.nodes[u]["y"]), (G.nodes[v]["x"], G.nodes[v]["y"])])
        names.append(name.strip())
        lines.append(line)
    return names, STRtree(lines)


# ---------------------------------------------------------------------------
# 5. Clicking on the map: fake incidents

def read_new_click(map_output: dict | None) -> tuple[float, float] | None:
    """The (lat, lon) of a NEW click on the map, or None.

    The map widget reports its last click on every re-run, not just once. So
    pressing any button afterwards (Reset, Clear trip) would "replay" that
    click and add the same incident again. We remember the click we already
    handled in st.session_state["last_click"] and skip it.
    """
    clicked = (map_output or {}).get("last_clicked")
    if not clicked:
        return None
    point = (clicked["lat"], clicked["lng"])
    if point == st.session_state["last_click"]:
        return None
    st.session_state["last_click"] = point
    return point


# The street numbers routing.add_incident changes, saved so Reset can undo them.
INCIDENT_ATTRIBUTES: tuple[str, ...] = ("past_crimes", "crime_score", "model_risk_score")


def add_incident(data: DemoData, node: int) -> None:
    """A map click: record a fake incident at an intersection with the team's
    routing.add_incident, so the paths that avoid crime re-route around it.
    Edits data.G in place. The Shortest path never changes (it only uses length).

    routing.add_incident has no undo, so first we save the crime numbers of
    every street it will change (the streets that start or end at this
    intersection), the first time each one changes. reset_incidents puts them back.
    """
    G = data.G
    streets = set(G.in_edges(node, keys=True)) | set(G.out_edges(node, keys=True))
    for u, v, key in streets:
        if (u, v, key) not in data.saved_edges:
            edge = G.edges[u, v, key]
            data.saved_edges[(u, v, key)] = {
                name: edge[name] for name in INCIDENT_ATTRIBUTES if name in edge
            }

    routing.add_incident(G, node, count=INCIDENTS_PER_CLICK)
    data.incidents.append(node)


def reset_incidents(data: DemoData) -> None:
    """Undo every fake incident: put the saved street values back."""
    for (u, v, key), saved in data.saved_edges.items():
        data.G.edges[u, v, key].update(saved)
    data.saved_edges.clear()
    data.incidents.clear()


# ---------------------------------------------------------------------------
# 6. The three paths and their numbers

def compute_paths(data: DemoData, source: int, target: int) -> dict[PathName, Route]:
    """The team's three user paths, keyed "shortest", "fewest_incidents",
    "best_lit" 

    Streamlit re-runs the page for every click A* over the whole city takes a moment, so the last answer is
    kept in st.session_state and reused while the trip and the fake incidents are the same.
    """
    question = (source, target, tuple(data.incidents), data.has_model)
    saved = st.session_state.get("route_cache")
    if saved is not None and saved[0] == question:
        return saved[1]

    # Uses the ML risk (config.USER_CRIME_SOURCE); if it isn't loaded,
    # user_routes falls back to past crime counts by itself.
    routes = routing.user_routes(data.G, source, target)
    st.session_state["route_cache"] = (question, routes)
    return routes


def path_table(routes: dict[PathName, Route], described: dict[PathName, dict]) -> pd.DataFrame:
    """One row per path: length, extra % vs shortest, past incidents, % lit
    and isolated metres. A "Note" flags paths longer than
    config.MAX_DETOUR_RATIO x the shortest.

    `described` is the team's routing.describe_user_routes, so the app, the
    sentences and the report use one definition. "Past incidents" = past
    crimes at the corners the path passes (the streets' past_crimes).
    """
    shortest_m = routes["shortest"].length_m
    rows = []
    for name, route in routes.items():
        stats = described[name]["stats"]
        extra = route.length_m / shortest_m - 1 if shortest_m > 0 else 0.0
        too_long = route.length_m > config.MAX_DETOUR_RATIO * shortest_m
        rows.append({
            "Path": PATH_STYLE[name][0],
            "Length (km)": round(stats["length_m"] / 1000, 2),
            "Extra distance travelled": "—" if name == "shortest" else f"+{extra:.0%}",
            "Past incidents": round(stats["past_crimes"]),
            "% lit": round(stats["pct_lit"]),
            "Isolated (m)": round(stats["isolated_m"]),
            "Note": f"over +{config.MAX_DETOUR_RATIO - 1:.0%} detour" if too_long else "",
        })
    return pd.DataFrame(rows).set_index("Path")


def path_summaries_html(routes: dict[PathName, Route], described: dict[PathName, dict]) -> str:
    """The legend and the team's sentence for each path, as one list: a colour
    swatch matching the map, the path's name, then its sentence"""
    items = []
    for name in routes:
        label, colour = PATH_STYLE[name]
        swatch = (f"border-top: 5px solid {colour}; "
                  "display: inline-block; width: 32px; margin-right: 8px; vertical-align: middle;")
        items.append(
            f"<div style='margin-bottom: 0.6em'><span style='{swatch}'></span><b>{label}</b><br>"
            f"<span style='font-size: 0.9em'>{described[name]['sentence']}</span></div>"
        )
    return "".join(items)


# ---------------------------------------------------------------------------
# 7. Drawing the map, and the page layout

def base_map() -> folium.Map:
    """The background map. It is built the same way on every run, so the
    map widget keeps the user's pan and zoom; only the layer from
    draw_paths changes.

    The OpenStreetMap tiles get the class "muted-tiles", and a small style
    rule turns them dark (TILE_FILTER). """

    m = folium.Map(location=MAP_START_CENTRE, zoom_start=MAP_START_ZOOM,
                   tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", class_name="muted-tiles").add_to(m)
    m.get_root().header.add_child(folium.Element(f"""<style>
        .muted-tiles {{ filter: {TILE_FILTER}; }}
        .leaflet-container {{ background: #0B111C; }}
        /* zoom buttons, scale bar and credit line in the page's dark colours */
        .leaflet-bar a {{ background: #131C2C; color: #E9E4DA; border-color: #2A3448; }}
        .leaflet-bar a:hover {{ background: #1B2638; color: #FFFFFF; }}
        .leaflet-control-scale-line {{ background: rgba(11, 17, 28, 0.75); color: #E9E4DA;
                                       border-color: #E9E4DA; }}
        .leaflet-control-attribution {{ background: rgba(11, 17, 28, 0.75) !important; color: #B9B3A8; }}
        .leaflet-control-attribution a {{ color: {GOLD}; }}
    </style>"""))
    return m


def draw_paths(data: DemoData, routes: dict[PathName, Route]) -> folium.FeatureGroup:
    """Build the layer drawn on top of the map: the paths in their PATH_STYLE
    colours (with a tooltip each), start and end markers and fake incident
    markers. (The legend is beside the map, with the table.)"""
    layer = folium.FeatureGroup(name="Paths")

    # Widest first (see PATH_WIDTH), so overlapping paths all stay visible.
    for name in sorted(routes, key=lambda p: -PATH_WIDTH[p]):
        route = routes[name]
        label, colour = PATH_STYLE[name]
        folium.PolyLine(
            path_latlon(data.G, name, route),
            color=colour, weight=PATH_WIDTH[name], opacity=0.85,
            tooltip=f"{label}: {route.length_m / 1000:.2f} km",
        ).add_to(layer)

    # Start and end markers.
    # Icons are Font Awesome ("fa"):
    for key, label, colour, icon in [("start", "Start", "green", "play"), ("end", "End", "red", "flag")]:
        node = st.session_state[key]
        if node is not None:
            folium.Marker(node_latlon(data.G, node), tooltip=label,
                          icon=folium.Icon(color=colour, icon=icon, prefix="fa")).add_to(layer)

    # Fake incidents: one marker per intersection, with how many were added there.
    for node, count in Counter(data.incidents).items():
        folium.Marker(
            node_latlon(data.G, node),
            tooltip=f"Fake incident x{count} (demo only, not real data)",
            icon=folium.Icon(color="darkred", icon="exclamation", prefix="fa"),
        ).add_to(layer)
    return layer


def node_latlon(G: nx.MultiDiGraph, node: int) -> tuple[float, float]:
    """(lat, lon) of an intersection."""
    return to_latlon(G.nodes[node]["x"], G.nodes[node]["y"])


def path_latlon(G: nx.MultiDiGraph, name: PathName, route: Route) -> list[list[tuple[float, float]]]:
    """The path as (lat, lon) lines, one per street, following the real
    street shapes. Uses the team's evaluation.route_line with the path's own
    weights, so where two corners are joined by several streets, the one A*
    actually chose is drawn. folium draws a list of lines as one path."""
    weights = Weights() if name == "shortest" else routing.preset_weights(name, route.risk_source)
    lines = []
    for street in evaluation.route_line(G, route, weights).geoms:
        xs, ys = street.xy
        lons, lats = _METRES_TO_LATLON.transform(list(xs), list(ys))   # all points in one call
        lines.append(list(zip(lats, lons)))
    return lines


def path_focus(G: nx.MultiDiGraph, routes: dict[PathName, Route]) -> tuple[tuple[float, float], int]:
    """Map centre (lat, lon) and zoom level that show all the paths."""
    nodes = {n for route in routes.values() for n in route.nodes}
    xs = [G.nodes[n]["x"] for n in nodes]
    ys = [G.nodes[n]["y"] for n in nodes]
    centre = to_latlon((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
    span_m = max(max(xs) - min(xs), max(ys) - min(ys))
    # Each zoom level halves the distance shown; these fit the map's height.
    zoom = 16 if span_m < 1_200 else 15 if span_m < 2_500 else 14 if span_m < 5_000 else 13
    return centre, zoom


def instruction() -> str:
    """One line telling the user what a click on the map will do next."""
    if st.session_state["mode"] == "incident":
        return ("Click on the map to add a fake incident at the nearest corner. "
                "The paths that avoid incidents will re-route around it.")
    if st.session_state["start"] is None:
        return "Click on the map to choose a **start**, or pick a demo trip in the sidebar."
    if st.session_state["end"] is None:
        return "Now click to choose the **end**."
    return "Click again to start a new trip."


def page_style() -> None:
    """The extra touches of the design that the theme file can't do: the
    background picture, a see-through sidebar,
    rounded map corners, the brand line and the small capital-letter line.

    Streamlit has no setting for these, so they are CSS rules aimed at
    Streamlit's own element names (data-testid). If a future Streamlit renames
    them, the page still works, it just loses that touch.
    """
    st.markdown(f"""<style>
    .stApp {{
        /* anchored top right: on screens narrower than the picture, only the
           empty left side is cut off, never the Parliament and the moon */
        background: #0B111C url("{BACKGROUND_URL}") right top / cover no-repeat fixed;
    }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stSidebar"] {{
        background: rgba(8, 12, 22, 0.86);
        border-right: 1px solid rgba(231, 184, 92, 0.14);
    }}
    iframe[title="streamlit_folium.st_folium"] {{ border-radius: 0.5rem; }}
    .sw-brand {{ display: flex; align-items: center; gap: 0.65rem; font-family: Lora, serif;
                 font-size: 1.45rem; font-weight: 600; color: #F2EBDD; margin: -2.2rem 0 1rem 0; }}
    .sw-eyebrow {{ color: {GOLD}; letter-spacing: 0.32em; font-size: 0.78rem; text-transform: uppercase;
                   margin-bottom: -1.4rem; }}
    </style>""", unsafe_allow_html=True)


# A simple shield with a gold outline and a half-filled inside: the brand mark.
SHIELD_SVG: str = (
    '<svg width="30" height="34" viewBox="0 0 30 34" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M15 1.5 L27.5 6 V16 C27.5 24 22 29.5 15 32.5 C8 29.5 2.5 24 2.5 16 V6 Z" '
    f'fill="#0B111C" stroke="{GOLD}" stroke-width="2.2"/>'
    f'<path d="M15 6 L23 9 V16 C23 21.5 19.6 25.6 15 27.9 Z" fill="{GOLD}"/>'
    '</svg>'
)


def main() -> None:
    """Page layout: sidebar (click mode, the trip, demo trips, resets) ->
    paths -> map (a click picks start/end or adds an incident) beside the
    paths' summary and table."""
    st.set_page_config(page_title=APP_NAME, layout="wide")
    page_style()
    st.sidebar.markdown(f'<div class="sw-brand">{SHIELD_SVG}{APP_NAME}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sw-eyebrow">{EYEBROW}</div>', unsafe_allow_html=True)
    st.title("Safer night walking routes in Ottawa")

    data = load_resources()
    init_state()
    # ---- Sidebar: click mode and the trip, then demo trips and resets -----
    st.sidebar.segmented_control(
        ":material/touch_app: A click on the map", list(CLICK_MODES),
        format_func=CLICK_MODES.get, key="mode", required=True,   # one is always on
    )
    for which, icon in (("start", ":material/trip_origin:"), ("end", ":material/location_on:")):
        label = st.session_state[f"{which}_label"]
        st.sidebar.markdown(f"{icon} **{which.capitalize()}:** {label or '*not chosen*'}")
    st.sidebar.divider()
    preset_trip_picker(data.G)
    st.sidebar.button("Clear trip", on_click=_clear_trip, icon=":material/delete:")

    st.sidebar.divider()
    st.sidebar.subheader(":material/warning: Fake incidents")
    hint = ("Click on the map to add one." if st.session_state["mode"] == "incident"
            else f"Switch the click to \"{CLICK_MODES['incident']}\" to add one.")
    st.sidebar.caption(f"{len(data.incidents)} added. {hint}")
    st.sidebar.button("Reset incidents", on_click=reset_incidents, args=(data,),
                      icon=":material/refresh:", disabled=not data.incidents)
    if data.model_note:
        st.sidebar.info(data.model_note)

    # ---- Routes -----------------------------------------------------------
    routes: dict[PathName, Route] = {}
    trip = current_trip()
    if trip is not None:
        try:
            with st.spinner("Finding paths..."):
                routes = compute_paths(data, *trip)
        except nx.NetworkXNoPath:
            st.warning("No walking route joins these two points. Try another end point.")

    # Move the map to a NEW trip once (e.g. a demo trip off-screen). After
    # that the user's own panning and zooming are left alone.
    if routes and trip != st.session_state.get("focused_trip"):
        st.session_state["focused_trip"] = trip
        st.session_state["map_focus"] = path_focus(data.G, routes)
    centre, zoom = st.session_state.get("map_focus", (MAP_START_CENTRE, MAP_START_ZOOM))

    # A message left by the last click (e.g. "too far from a street").
    message = st.session_state.pop("message", None)
    if message:
        st.warning(message)
    st.markdown(instruction())

    # ---- Map beside the paths' summary and table -------------------------
    map_column, table_column = st.columns([3, 2])
    with map_column, st.container(border=True):
        map_output = st_folium(
            base_map(),
            feature_group_to_add=draw_paths(data, routes),
            key="map",
            center=centre,
            zoom=zoom,
            height=MAP_HEIGHT_PX,
            use_container_width=True,
            returned_objects=["last_clicked"],   # re-run on clicks only, not on pan/zoom
        )
    with table_column:
        if routes:
            with st.container(border=True):
                described = routing.describe_user_routes(data.G, routes)
                st.subheader("3 possible paths")
                st.markdown(path_summaries_html(routes, described), unsafe_allow_html=True)
                table = path_table(routes, described)
                if not table["Note"].any():               # no warnings: hide the empty row
                    table = table.drop(columns="Note")
                # Paths as columns, measures as rows: fits beside the map.
                st.table(table.T.astype(str))

    # ---- Handle a new click, then re-run so the page shows its result ------
    click = read_new_click(map_output)
    if click is not None:
        if st.session_state["mode"] == "pick":
            st.session_state["message"] = pick_points(data.G, *click)
        else:
            node = snap_point(data.G, *click)
            if node is None:
                st.session_state["message"] = TOO_FAR_MESSAGE
            else:
                add_incident(data, node)
        st.rerun()


def _clear_trip() -> None:
    """Button callback: forget the start and end and the demo trip choice."""
    st.session_state["start"] = st.session_state["end"] = None
    st.session_state["start_label"] = st.session_state["end_label"] = None
    st.session_state["preset"] = NO_PRESET


if __name__ == "__main__":
    main()
