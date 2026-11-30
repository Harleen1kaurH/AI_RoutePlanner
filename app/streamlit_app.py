"""Phase 7: demo map.

Owner: UI person

Run:  streamlit run app/streamlit_app.py
Needs: street_graph_demo.graphml (Phase 2, cut-off config.DEMO_CUTOFF) and
       crime_snapped.parquet (Phase 2).
       node_risk_demo.parquet (Phase 3) is optional: without it the app shows
       Routes 1 and 2 only, and says the ML route isn't ready yet.

How a Streamlit page works: every time the user clicks or moves a slider, this
whole file runs again from the top. What this visitor has chosen (start, end,
click mode) lives in st.session_state, which survives re-runs. Anything slow
(the street graph) is loaded once with @st.cache_resource and shared.

The whole study area is loaded (about 104,000 intersections), and the map opens
on downtown. The first start takes about a minute; after that it's instant.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import folium
import geopandas as gpd
import networkx as nx
import pandas as pd
import streamlit as st
from pyproj import Transformer

from saferoutes import config, evaluation, routing, street_graph
from saferoutes.routing import RiskSource, Route, Weights

# ---------------------------------------------------------------------------
# Settings for the page
# ---------------------------------------------------------------------------
# A copy of the demo graph in Python's own fast format. Made automatically the
# first time the app runs, and remade whenever the .graphml file is newer.
# It sits in data/processed/, so Git ignores it.
GRAPH_CACHE: Path = config.STREET_GRAPH_DEMO.with_suffix(".pickle")

# Where the map opens (downtown Ottawa, latitude/longitude) and how far in.
MAP_START_CENTRE: tuple[float, float] = (45.4231, -75.6950)
MAP_START_ZOOM: int = 15

# Ready-made demo trips: name -> ((start lat, lon), (end lat, lon)).
# Picked by trying trips between well-known places: on these, the safer route
# clearly differs from the shortest, passes fewer past reports, and stays
# within the 25% detour target (checked with the default weights).
PRESET_TRIPS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "Carleton University → Lansdowne Park": ((45.3876, -75.6960), (45.3986, -75.6838)),
    "Chinatown → uOttawa": ((45.4110, -75.7060), (45.4246, -75.6860)),
    "LeBreton Flats → Sandy Hill": ((45.4140, -75.7160), (45.4230, -75.6800)),
    "Ottawa Train Station → Vanier": ((45.4166, -75.6517), (45.4365, -75.6620)),
}
NO_PRESET: str = "None (click on the map)"

# Weight sliders: label shown, and the help text under the (?) icon.
WEIGHT_SLIDERS: dict[str, tuple[str, str]] = {
    "crime": ("Past crimes", "Avoid streets near places with past night-time crimes."),
    "dark": ("Dark streets", "Avoid streets with few or no street lights."),
    "isolated": ("Isolated paths", "Avoid park paths, alleys, parking lots and underpasses."),
}
# A click farther than this from any intersection is ignored (e.g. a click in
# the river or outside the study area would otherwise snap somewhere odd).
MAX_CLICK_DISTANCE_M: float = 150.0

# How many night crimes one "Add incident" click adds at an intersection.
# Click the same spot again to add more.
FAKE_CRIMES_PER_INCIDENT: int = 1

WEIGHT_MAX: float = 2.0     # slider range is 0 to this
WEIGHT_STEP: float = 0.1

# Name and colour of each route. Colour-blind-safe colours.
ROUTE_STYLE: dict[RiskSource, tuple[str, str]] = {
    "none": ("Shortest", "#009E73"),              # green
    "counts": ("Safer (past reports)", "#0072B2"),  # blue
    "model": ("Safer (ML model)", "#E69F00"),     # orange
}


@dataclass
class DemoData:
    """Everything the page needs, loaded once."""

    G: nx.MultiDiGraph                 # street graph with all safety numbers
    node_risk: pd.DataFrame | None     # ML risk per intersection; None if Phase 3 isn't ready
    night_crimes: gpd.GeoDataFrame     # past night person-crimes, for "Past reports within 50 m"
    model_note: str = ""               # why the ML route is off, shown on the page

    # Fake incidents (function 5). Kept here, not in st.session_state, because
    # they change the shared graph: if the page is refreshed mid-demo, the
    # graph still has them, so the list and the undo values must survive too.
    incidents: list[int] = field(default_factory=list)   # intersections, in the order added
    saved_edges: dict[tuple[int, int, int], tuple[float, float]] = field(default_factory=dict)
    #   (u, v, key) of a changed street -> its (past_crimes, crime_score) before any incident

    @property
    def has_model(self) -> bool:
        """True when Route 3 can be drawn."""
        return self.node_risk is not None


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the Ottawa street map (about a minute the first time)...")
def load_resources() -> DemoData:
    """Load the graph, the ML risk (if it exists) and the past crimes, once.

    @st.cache_resource means this runs only on the first visit; every re-run
    after that gets the same DemoData back instantly.
    """
    G = _load_graph(config.STREET_GRAPH_DEMO, GRAPH_CACHE)

    # Safety check: the demo must use the graph built for DEMO_CUTOFF,
    # not the evaluation one.
    if G.graph.get("crime_cutoff") != str(config.DEMO_CUTOFF):
        raise ValueError(
            f"{config.STREET_GRAPH_DEMO.name} has crime cut-off {G.graph.get('crime_cutoff')}, "
            f"expected {config.DEMO_CUTOFF}. Re-run 'python scripts/02_build_graph.py'."
        )

    # Route 3 needs the ML risk from Phase 3. If it isn't there yet (or doesn't
    # cover every intersection), the app still works with Routes 1 and 2.
    node_risk, model_note = None, ""
    if not config.NODE_RISK_DEMO.exists():
        model_note = "The ML route will appear once Phase 3 has made node_risk_demo.parquet."
    else:
        try:
            node_risk = pd.read_parquet(config.NODE_RISK_DEMO)
            routing.attach_model_risk(G, node_risk)   # adds model_risk_score to every street
        except (ValueError, KeyError, NotImplementedError) as error:
            node_risk, model_note = None, f"The ML route is off: {error}"

    return DemoData(G=G, node_risk=node_risk, night_crimes=_night_crimes(), model_note=model_note)


def _load_graph(graphml_path: Path, cache_path: Path) -> nx.MultiDiGraph:
    """Read the graph from the fast copy if it's up to date, else from GraphML.

    GraphML is text, so reading 337,000 streets takes about a minute. A pickle
    is Python's own binary format and loads in seconds. We only trust the
    pickle if it is newer than the GraphML, so rebuilding Phase 2 is picked up.
    """
    if not graphml_path.exists():
        raise FileNotFoundError(
            f"{graphml_path} not found. Run 'python scripts/02_build_graph.py' first."
        )

    if cache_path.exists() and cache_path.stat().st_mtime >= graphml_path.stat().st_mtime:
        with open(cache_path, "rb") as file:
            return pickle.load(file)

    G = street_graph.load_graph(graphml_path)     # Phase 2's loader: restores number types
    with open(cache_path, "wb") as file:
        pickle.dump(G, file, protocol=pickle.HIGHEST_PROTOCOL)
    return G


def _night_crimes() -> gpd.GeoDataFrame:
    """Night crimes against the person from CRIME_HISTORY_START up to DEMO_CUTOFF.

    These are the same crimes Phase 2 counted for crime_score on the demo
    graph, so "Past reports within 50 m" in the table measures what Route 2
    was steered away from. Display only: routing never reads this table.
    """
    crime = gpd.read_parquet(config.CRIME_SNAPPED)
    in_window = (crime["occurred_date"] >= pd.Timestamp(config.CRIME_HISTORY_START)) & (
        crime["occurred_date"] < pd.Timestamp(config.DEMO_CUTOFF)
    )
    keep = crime["is_person"] & crime["is_night"] & in_window
    return crime.loc[keep, ["offence_id", "occurred_date", "geometry"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Coordinates: the map speaks latitude/longitude, the graph speaks metres
# ---------------------------------------------------------------------------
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
    """The intersection closest to a map point (uses routing.nearest_node)."""
    return routing.nearest_node(G, *to_metres(lat, lon))


# ---------------------------------------------------------------------------
# 2. Page state (what survives a re-run)
# ---------------------------------------------------------------------------
# What this visitor's page remembers between re-runs, and its starting value.
STATE_DEFAULTS: dict[str, object] = {
    "start": None,        # start intersection (node id), None until chosen
    "end": None,          # end intersection (node id), None until chosen
    "mode": "pick",       # what a map click does: "pick" start/end, or "incident"
    "last_click": None,   # (lat, lon) of the click already handled
}


def init_state() -> None:
    """Put the starting values into st.session_state on the first run.

    Later runs skip keys that already exist, so the user's start, end and
    mode are kept when the file re-runs after a click.
    """
    for key, value in STATE_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ---------------------------------------------------------------------------
# 3. Sidebar controls
# ---------------------------------------------------------------------------
def weight_sliders() -> Weights:
    """Sidebar sliders for the crime, darkness and isolation weights
    (start at config.DEFAULT_WEIGHTS), with a reset button.

    Each slider has a key ("w_crime", ...), so Streamlit keeps its value in
    st.session_state; that is what lets the reset button change it.
    """
    st.sidebar.subheader("How much to avoid")
    st.sidebar.caption("0 = ignore. Higher = accept a longer walk to avoid it.")

    for name in WEIGHT_SLIDERS:                       # first run: start at the defaults
        st.session_state.setdefault(f"w_{name}", config.DEFAULT_WEIGHTS[name])

    values = {}
    for name, (label, help_text) in WEIGHT_SLIDERS.items():
        values[name] = st.sidebar.slider(
            label, min_value=0.0, max_value=WEIGHT_MAX, step=WEIGHT_STEP,
            key=f"w_{name}", help=help_text,
        )
    st.sidebar.button("Reset weights", on_click=_reset_weights)
    return Weights(crime=values["crime"], dark=values["dark"], isolated=values["isolated"])


def _reset_weights() -> None:
    """Button callback: put every slider back to config.DEFAULT_WEIGHTS.
    Callbacks run before the page re-runs, so the sliders show the new values."""
    for name in WEIGHT_SLIDERS:
        st.session_state[f"w_{name}"] = config.DEFAULT_WEIGHTS[name]


def preset_trip_picker(G: nx.MultiDiGraph) -> None:
    """Sidebar dropdown of ready-made demo trips. Picking one sets the start
    and end in st.session_state, so the demo doesn't depend on lucky clicks."""
    # A map click asked for the dropdown to go back to "None" (see pick_points).
    # A widget's value can only be changed BEFORE it is drawn, so it's done here.
    if st.session_state.pop("clear_preset", False):
        st.session_state["preset"] = NO_PRESET

    st.sidebar.selectbox(
        "Demo trip",
        [NO_PRESET, *PRESET_TRIPS],
        key="preset",
        on_change=_apply_preset,      # runs only when the choice changes
        args=(G,),
    )


def _apply_preset(G: nx.MultiDiGraph) -> None:
    """Dropdown callback: snap the chosen trip's two places to intersections."""
    choice = st.session_state["preset"]
    if choice == NO_PRESET:
        return                         # keep whatever the user clicked
    (start_lat, start_lon), (end_lat, end_lon) = PRESET_TRIPS[choice]
    st.session_state["start"] = snap_to_node(G, start_lat, start_lon)
    st.session_state["end"] = snap_to_node(G, end_lat, end_lon)


# ---------------------------------------------------------------------------
# 4. Clicking on the map
# ---------------------------------------------------------------------------
def read_new_click(map_output: dict | None) -> tuple[float, float] | None:
    """The (lat, lon) of a NEW click on the map, or None.

    The map widget reports its last click on every re-run, not just once, so
    moving a slider would "replay" the old click. We remember the click we
    already handled in st.session_state["last_click"] and skip it.
    """
    clicked = (map_output or {}).get("last_clicked")
    if not clicked:
        return None
    point = (clicked["lat"], clicked["lng"])
    if point == st.session_state["last_click"]:
        return None
    st.session_state["last_click"] = point
    return point


TOO_FAR_MESSAGE: str = (
    f"No street within {MAX_CLICK_DISTANCE_M:.0f} m of that click. Click closer to a street."
)


def snap_click(G: nx.MultiDiGraph, lat: float, lon: float) -> int | None:
    """The intersection nearest a click, or None if it's farther than
    MAX_CLICK_DISTANCE_M (a click in the river or outside the study area)."""
    node = snap_to_node(G, lat, lon)
    x, y = to_metres(lat, lon)
    distance = ((G.nodes[node]["x"] - x) ** 2 + (G.nodes[node]["y"] - y) ** 2) ** 0.5
    return node if distance <= MAX_CLICK_DISTANCE_M else None


def pick_points(G: nx.MultiDiGraph, lat: float, lon: float) -> str | None:
    """Handle one click in "pick start/end" mode: 1st click = start,
    2nd = end, 3rd = a new start (the old trip is cleared).

    The click is snapped to the nearest intersection with routing.nearest_node.
    Returns a short message to show the user if the click was not used, else None.
    """
    node = snap_click(G, lat, lon)
    if node is None:
        return TOO_FAR_MESSAGE

    state = st.session_state
    if state["start"] is None or state["end"] is not None:
        # No trip yet, or a full trip already: this click starts a new trip.
        state["start"], state["end"] = node, None
    elif node == state["start"]:
        return "That's the start point. Click somewhere else for the end."
    else:
        state["end"] = node

    # The trip is now the user's own, not a demo trip: reset the dropdown.
    state["clear_preset"] = True
    return None


def current_trip() -> tuple[int, int] | None:
    """(start node, end node) if both are chosen, else None."""
    start, end = st.session_state["start"], st.session_state["end"]
    if start is None or end is None:
        return None
    return start, end


# ---------------------------------------------------------------------------
# 5. Fake incidents
# ---------------------------------------------------------------------------
def add_incident(data: DemoData, node: int) -> None:
    """Demo button: add one fake night crime at an intersection, raising the
    crime numbers on its streets so the routes change. Edits data.G in place
    and remembers the old values, so reset_incidents can undo it.

    Same arithmetic as Phase 2 (street_graph.street_scores):
        past_crimes = average of the street's two end intersections
                      -> one more crime at one end adds 1/2
                         (a loop street that starts and ends here adds 1)
        crime_score = past_crimes / city average, capped at CRIME_SCORE_CAP
    The city average is kept as Phase 2 saved it: one crime among ~337,000
    streets barely moves it, and keeping it fixed means no other street changes.

    Only Route 2 reacts. Route 3's model_risk_score is the model's prediction
    made at DEMO_CUTOFF; a new crime would only change it after re-training.
    The fake crime is NOT added to night_crimes, so "Past reports within 50 m"
    stays real data.
    """
    G = data.G
    average = G.graph["crime_score_average"]

    # Every street that starts or ends at this intersection. A MultiDiGraph
    # stores each direction (and each parallel street) as its own edge,
    # identified by (u, v, key); the set removes a loop street counted twice.
    streets = set(G.in_edges(node, keys=True)) | set(G.out_edges(node, keys=True))

    for u, v, key in streets:
        edge = G.edges[u, v, key]
        # Remember the ORIGINAL values the first time this street changes.
        if (u, v, key) not in data.saved_edges:
            data.saved_edges[(u, v, key)] = (edge["past_crimes"], edge["crime_score"])

        ends_here = (u == node) + (v == node)            # 1 for a normal street, 2 for a loop
        edge["past_crimes"] += FAKE_CRIMES_PER_INCIDENT * ends_here / 2
        edge["crime_score"] = min(edge["past_crimes"] / average, config.CRIME_SCORE_CAP)

    data.incidents.append(node)


def reset_incidents(data: DemoData) -> None:
    """Undo every fake incident: put the saved street values back."""
    for (u, v, key), (past_crimes, crime_score) in data.saved_edges.items():
        edge = data.G.edges[u, v, key]
        edge["past_crimes"], edge["crime_score"] = past_crimes, crime_score
    data.saved_edges.clear()
    data.incidents.clear()


# ---------------------------------------------------------------------------
# 6. Routes and their numbers
# ---------------------------------------------------------------------------
def compute_routes(
    data: DemoData, source: int, target: int, weights: Weights
) -> dict[RiskSource, Route]:
    """The three routes (or two, if the ML risk isn't loaded), keyed
    "none", "counts", "model". Raises nx.NetworkXNoPath if there is no route.

    Streamlit re-runs the page for every click, even ones that don't change
    the trip (e.g. switching the click mode). A* over the whole city takes a
    moment, so the last answer is kept in st.session_state and reused while
    the trip, the weights and the fake incidents are all the same.
    """
    question = (source, target, weights, tuple(data.incidents), data.has_model)
    saved = st.session_state.get("route_cache")
    if saved is not None and saved[0] == question:
        return saved[1]

    if data.has_model:
        routes = routing.three_routes(data.G, source, target, weights)
    else:   # Phase 3 not ready: Routes 1 and 2 only
        routes = {
            "none": routing.shortest_route(data.G, source, target),
            "counts": routing.safer_route_counts(data.G, source, target, weights),
        }
    st.session_state["route_cache"] = (question, routes)
    return routes


def route_stats(data: DemoData, routes: dict[RiskSource, Route]) -> pd.DataFrame:
    """One row per route: length, extra % vs shortest, past reports within 50 m,
    % lit and isolated metres. Flags routes longer than
    config.MAX_DETOUR_RATIO x the shortest.

    The measuring itself is Phase 6's evaluation.route_measures, so the demo
    table and the report measure routes the same way. Here it is given the
    past night crimes (data.night_crimes) instead of the test-period ones.
    """
    shortest_m = routes["none"].length_m
    rows = []
    for risk_source, route in routes.items():
        measures = evaluation.route_measures(data.G, route, data.night_crimes)
        extra = route.length_m / shortest_m - 1 if shortest_m > 0 else 0.0
        too_long = route.length_m > config.MAX_DETOUR_RATIO * shortest_m
        rows.append({
            "Route": ROUTE_STYLE[risk_source][0],
            "Length (km)": round(route.length_m / 1000, 2),
            "Extra vs shortest": "—" if risk_source == "none" else f"+{extra:.0%}",
            "Past reports within 50 m": int(measures["crimes_passed"]),
            "% lit": round(measures["pct_lit"]),
            "Isolated (m)": round(measures["isolated_m"]),
            "Note": f"over +{config.MAX_DETOUR_RATIO - 1:.0%} detour" if too_long else "",
        })
    return pd.DataFrame(rows).set_index("Route")


# ---------------------------------------------------------------------------
# 7. Drawing
# ---------------------------------------------------------------------------
def draw_routes(G: nx.MultiDiGraph, routes: dict[RiskSource, Route]) -> folium.Map:
    """Build the map: the routes in their ROUTE_STYLE colours (with a
    tooltip each), start and end markers, fake incident markers, and a legend."""
    raise NotImplementedError


def main() -> None:
    """Page layout: sidebar (mode, preset trip, weights, reset) -> routes ->
    map (clicks go to pick_points or add_incident) -> stats table."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
