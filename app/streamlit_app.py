"""Phase 7: demo app.

Owner: UI person

Run:  streamlit run app/streamlit_app.py
Needs: street_graph_demo.graphml (Phase 2, cut-off config.DEMO_CUTOFF) and
       node_risk_demo.parquet (Phase 3), made from the same street map.
       Without the ML file the app still runs: routing.user_routes then uses
       past crime counts in place of the ML risk, and the sidebar says so.

What the page does:
  - The user types a start and a destination (or picks a demo trip).
  - The team's three paths are drawn: Shortest, Fewest past incidents and
    Best lit (routing.user_routes), with a table and one sentence per path.
  - A click on the map adds a fake incident at the nearest corner, and the
    paths that avoid incidents re-route around it; "Reset incidents" undoes it.

How a Streamlit page works: every time the user clicks or presses a button,
this whole file runs again from the top. What this visitor has chosen (start,
end, the addresses found) lives in st.session_state, which survives re-runs.
Anything slow (the street graph) is loaded once with @st.cache_resource and shared.

The whole study area is loaded (about 104,000 intersections), and the map opens
on downtown. The first start takes about 25 seconds; after that, about 3.
"""

from __future__ import annotations

import pickle
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import folium
import networkx as nx
import pandas as pd
import streamlit as st
from geopy.exc import GeopyError
from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import Nominatim
from pyproj import Transformer
from streamlit_folium import st_folium

from saferoutes import config, evaluation, routing, street_graph
from saferoutes.routing import Route, Weights

# The three user paths, keyed as in routing.user_routes.
PathName = str   # "shortest", "fewest_incidents" or "best_lit"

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
# Picked by trying trips between well-known places. Re-checked with the
# team's three paths (Dec 6 data): on each, "Fewest past incidents" and
# "Best lit" clearly differ from the shortest and stay within the 25% detour.
PRESET_TRIPS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "Carleton University → Lansdowne Park": ((45.3876, -75.6960), (45.3986, -75.6838)),
    "Chinatown → uOttawa": ((45.4110, -75.7060), (45.4246, -75.6860)),
    "LeBreton Flats → Sandy Hill": ((45.4140, -75.7160), (45.4230, -75.6800)),
    "Ottawa Train Station → Vanier": ((45.4166, -75.6517), (45.4365, -75.6620)),
}
NO_PRESET: str = "None (use the search boxes)"

# Address search (OpenStreetMap's Nominatim, through geopy). Its usage policy
# asks for a name that identifies the app and at most one search per second.
GEOCODER_APP_NAME: str = "comp3106-safer-night-routes-ottawa"
SEARCH_TIMEOUT_S: float = 10.0
# Only places inside the study area are returned (lon/lat box from config).
_WEST, _SOUTH, _EAST, _NORTH = config.STUDY_BBOX_LATLON
SEARCH_VIEWBOX: tuple[tuple[float, float], tuple[float, float]] = ((_NORTH, _WEST), (_SOUTH, _EAST))

# How many fake incidents one click on the map adds at the nearest
# intersection (passed to routing.add_incident). Click again to add more.
INCIDENTS_PER_CLICK: int = 1

# Name and colour of each path, as shown on the page (table headings, legend,
# map tooltips). The keys are the team's (routing.user_routes). Bright
# shades, so they show on the dark map; Best Lit is also dashed.
PATH_STYLE: dict[PathName, tuple[str, str]] = {
    "shortest": ("Shortest Path", "#22C55E"),                       # green
    "fewest_incidents": ("Fewest Past Incidents Path", "#F59E0B"),  # orange
    "best_lit": ("Best Lit Path", "#3B82F6"),                       # blue, dashed
}
# Line width and dash for each path. Drawn widest first, so where paths
# share streets all of them stay visible (a thin line on top of a wide one).
PATH_LINE: dict[PathName, tuple[int, str | None]] = {
    "shortest": (8, None),
    "fewest_incidents": (5, None),
    "best_lit": (3, "8 6"),          # dashed
}
MAP_HEIGHT_PX: int = 620

# The OpenStreetMap tiles are turned into a dark map to match the page: a CSS
# filter on the tiles only. invert() makes light streets dark; hue-rotate()
# turns the inverted colours back (water blue again, not orange); saturate()
# and brightness() keep it calm, so the coloured paths and markers stand out.
TILE_FILTER: str = "invert(100%) hue-rotate(180deg) saturate(0.35) brightness(0.9) contrast(0.9)"

# ---------- Page look (see also .streamlit/config.toml for colours and fonts) ----------
APP_NAME: str = "Ottawa SafeWalk"
EYEBROW: str = "Safer cities. Brighter nights."       # small gold line above the title
# The team's background picture, unchanged. Served from app/static/
# (server.enableStaticServing in .streamlit/config.toml).
BACKGROUND_URL: str = "app/static/midnight_gold_background.png"
GOLD: str = "#E7B85C"


@dataclass
class DemoData:
    """Everything the page needs, loaded once."""

    G: nx.MultiDiGraph                 # street graph with all safety numbers
    node_risk: pd.DataFrame | None     # ML risk per intersection; None if it couldn't be loaded
    model_note: str = ""               # why the ML risk is off, shown on the page

    # Fake incidents (section 5). Kept here, not in st.session_state, because
    # they change the shared graph: if the page is refreshed mid-demo, the
    # graph still has them, so the list and the undo values must survive too.
    incidents: list[int] = field(default_factory=list)   # intersections, in the order added
    saved_edges: dict[tuple[int, int, int], dict[str, float]] = field(default_factory=dict)
    #   (u, v, key) of a changed street -> its crime numbers before any incident

    @property
    def has_model(self) -> bool:
        """True when the ML risk is on the streets (model_risk_score)."""
        return self.node_risk is not None


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the Ottawa street map (about a minute the first time)...")
def load_resources() -> DemoData:
    """Load the graph and put the ML risk on its streets, once.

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

    # The user paths use the ML risk (config.USER_CRIME_SOURCE). It is read
    # with the team's read_node_table, which refuses a file made from a
    # different street map (its node IDs would point at the wrong corners).
    # If the file is missing or doesn't fit, the app still runs: user_routes
    # falls back to past crime counts, and the sidebar shows why.
    node_risk, model_note = None, ""
    try:
        node_risk = street_graph.read_node_table(config.NODE_RISK_DEMO, G)
        routing.attach_model_risk(G, node_risk)   # adds model_risk_score to every street
    except (FileNotFoundError, ValueError, KeyError) as error:
        node_risk = None
        model_note = f"ML risk not loaded, so the paths use past crime counts. ({error})"

    return DemoData(G=G, node_risk=node_risk, model_note=model_note)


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
    """The start/end intersection for a map point, using the team's
    routing.nearest_node: a corner within 15 m, otherwise the nearer end of
    the nearest street. Raises ValueError if the point is farther than
    config.ROUTE_SNAP_MAX_M (200 m) from every street (outside the map)."""
    node, _distance_m = routing.nearest_node(G, *to_metres(lat, lon))
    return node


# ---------------------------------------------------------------------------
# 2. Page state (what survives a re-run)
# ---------------------------------------------------------------------------
# What this visitor's page remembers between re-runs, and its starting value.
STATE_DEFAULTS: dict[str, object] = {
    "start": None,        # start intersection (node id), None until chosen
    "end": None,          # end intersection (node id), None until chosen
    "last_click": None,   # (lat, lon) of the click already handled
    "start_label": None,  # address the search found for the start, shown under the boxes
    "end_label": None,    # same for the end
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
# 3. Demo trips (sidebar dropdown)
# ---------------------------------------------------------------------------
def preset_trip_picker(G: nx.MultiDiGraph) -> None:
    """Sidebar dropdown of ready-made demo trips. Picking one sets the start
    and end in st.session_state. They work without internet, so the demo
    doesn't depend on the address search."""
    st.sidebar.selectbox(
        ":material/map: Demo trip",
        [NO_PRESET, *PRESET_TRIPS],
        key="preset",
        on_change=_apply_preset,      # runs only when the choice changes
        args=(G,),
    )


def _apply_preset(G: nx.MultiDiGraph) -> None:
    """Dropdown callback: snap the chosen trip's two places to intersections,
    and show the two place names in the search boxes."""
    choice = st.session_state["preset"]
    if choice == NO_PRESET:
        return                         # keep the current trip
    (start_lat, start_lon), (end_lat, end_lon) = PRESET_TRIPS[choice]
    st.session_state["start"] = snap_to_node(G, start_lat, start_lon)
    st.session_state["end"] = snap_to_node(G, end_lat, end_lon)
    start_name, end_name = choice.split(" → ")
    st.session_state["from_text"], st.session_state["to_text"] = start_name, end_name
    st.session_state["start_label"], st.session_state["end_label"] = start_name, end_name


# ---------------------------------------------------------------------------
# 4. Searching for the start and the destination
# ---------------------------------------------------------------------------
@st.cache_resource
def _geocoder():
    """OpenStreetMap's address search, wrapped so that searches are at least
    one second apart (Nominatim's usage policy). Made once and shared."""
    nominatim = Nominatim(user_agent=GEOCODER_APP_NAME, timeout=SEARCH_TIMEOUT_S)
    return RateLimiter(nominatim.geocode, min_delay_seconds=1.0, max_retries=1,
                       swallow_exceptions=False)


@st.cache_data(show_spinner=False, max_entries=500)
def find_place(query: str) -> tuple[float, float, str] | None:
    """(lat, lon, address found) for a typed place, or None if nothing in the
    study area matches. Raises geopy's GeopyError if the search service
    can't be reached (no internet, timeout).

    @st.cache_data remembers each answer, so the same text is never looked
    up twice (fast, and kind to the free service).
    """
    location = _geocoder()(query, exactly_one=True, country_codes="ca",
                           viewbox=SEARCH_VIEWBOX, bounded=True)
    if location is None:
        return None
    return location.latitude, location.longitude, location.address


def search_boxes(G: nx.MultiDiGraph) -> None:
    """"From" and "To" boxes and a "Find routes" button, at the top of the
    sidebar (one above the other, as the sidebar is narrow).

    They sit in a form, so typing doesn't re-run the page: nothing happens
    until the button is pressed. The search runs in the button's callback,
    before the page re-runs, so the new trip shows straight away.
    """
    with st.sidebar:
        with st.form("search"):
            st.text_input(":material/location_on: From", key="from_text", placeholder="e.g. Rideau Centre")
            st.text_input(":material/location_on: To", key="to_text", placeholder="e.g. 200 Lees Ave")
            st.form_submit_button("Find routes", on_click=_search_trip, args=(G,),
                                  type="primary", icon=":material/search:", width="stretch")

        # The addresses the search found, when they say more than what was
        # typed (a demo trip fills in its own place names, so nothing to add).
        labels = (st.session_state["start_label"], st.session_state["end_label"])
        typed = (st.session_state.get("from_text"), st.session_state.get("to_text"))
        if all(labels) and labels != typed:
            st.caption(f"From: {labels[0]}  \nTo: {labels[1]}")


def _search_trip(G: nx.MultiDiGraph) -> None:
    """Button callback: look up both places, snap each to an intersection and
    make them the new trip. Any problem is left in st.session_state["message"]
    and the old trip is kept."""
    queries = {"start": st.session_state["from_text"].strip(),
               "end": st.session_state["to_text"].strip()}
    if not all(queries.values()):
        st.session_state["message"] = "Type both a start and a destination."
        return

    found = {}
    for which, query in queries.items():
        try:
            place = find_place(query)
        except GeopyError:
            st.session_state["message"] = (
                "The address search isn't reachable right now (no internet?). "
                "Pick a demo trip in the sidebar instead.")
            return
        if place is None:
            st.session_state["message"] = f"Couldn't find \"{query}\" in Ottawa. Try a fuller address."
            return
        lat, lon, address = place
        node = snap_point(G, lat, lon)
        if node is None:
            st.session_state["message"] = f'"{query}" is outside the map. Try a place in Ottawa.'
            return
        found[which] = (node, _short_address(address))

    if found["start"][0] == found["end"][0]:
        st.session_state["message"] = "Start and destination are the same place. Try two different places."
        return

    st.session_state["start"], st.session_state["start_label"] = found["start"]
    st.session_state["end"], st.session_state["end_label"] = found["end"]
    st.session_state["preset"] = NO_PRESET      # the trip is the user's own now


def _short_address(address: str, parts: int = 3) -> str:
    """Nominatim's addresses are long ("Rideau Centre, 50, Rideau Street,
    Byward Market, ..., Ontario, K1N 9J7, Canada"); keep the first few parts."""
    return ", ".join(part.strip() for part in address.split(",")[:parts])


def snap_point(G: nx.MultiDiGraph, lat: float, lon: float) -> int | None:
    """The intersection for a searched or clicked point, or None if it's
    outside the map (farther than config.ROUTE_SNAP_MAX_M from every street)."""
    try:
        return snap_to_node(G, lat, lon)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# 5. Clicking on the map: fake incidents
#    (start and end come only from the search boxes or the demo trips, so a
#    misclick can never move them)
# ---------------------------------------------------------------------------
TOO_FAR_MESSAGE: str = (
    f"No street within {config.ROUTE_SNAP_MAX_M:.0f} m of that click. Click closer to a street."
)


def read_new_click(map_output: dict | None) -> tuple[float, float] | None:
    """The (lat, lon) of a NEW click on the map, or None.

    The map widget reports its last click on every re-run, not just once. So
    pressing any button afterwards (Reset, Find routes) would "replay" that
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
# ---------------------------------------------------------------------------
def compute_paths(data: DemoData, source: int, target: int) -> dict[PathName, Route]:
    """The team's three user paths, keyed "shortest", "fewest_incidents",
    "best_lit" (routing.user_routes, with the team's frozen weights).
    Raises nx.NetworkXNoPath if there is no route.

    Streamlit re-runs the page for every click, even ones that don't change
    the trip. A* over the whole city takes a moment, so the last answer is
    kept in st.session_state and reused while the trip and the fake
    incidents are the same.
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
    swatch matching the map, the path's name, then its sentence
    (routing.describe_user_routes, e.g. "... for 7% more walking (+194 m).")."""
    items = []
    for name in routes:
        label, colour = PATH_STYLE[name]
        dashed = PATH_LINE[name][1] is not None
        swatch = (f"border-top: 5px {'dashed' if dashed else 'solid'} {colour}; "
                  "display: inline-block; width: 32px; margin-right: 8px; vertical-align: middle;")
        items.append(
            f"<div style='margin-bottom: 0.6em'><span style='{swatch}'></span><b>{label}</b><br>"
            f"<span style='font-size: 0.9em'>{described[name]['sentence']}</span></div>"
        )
    return "".join(items)


# ---------------------------------------------------------------------------
# 7. Drawing the map, and the page layout
# ---------------------------------------------------------------------------
def base_map() -> folium.Map:
    """The background map. It is built the same way on every run, so the
    map widget keeps the user's pan and zoom; only the layer from
    draw_paths changes.

    The OpenStreetMap tiles get the class "muted-tiles", and a small style
    rule turns them dark (TILE_FILTER). Only the tiles: the paths and markers
    sit on other layers, so they keep their colours. The same style block
    gives the zoom buttons, scale bar and credit line the page's dark colours
    (they are inside the map's own frame, so the page's style can't reach them).
    """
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
        .leaflet-control-attribution a {{ color: #E7B85C; }}
    </style>"""))
    return m


def draw_paths(data: DemoData, routes: dict[PathName, Route]) -> folium.FeatureGroup:
    """Build the layer drawn on top of the map: the paths in their PATH_STYLE
    colours (with a tooltip each), start and end markers and fake incident
    markers. (The legend is beside the map, with the table.)"""
    layer = folium.FeatureGroup(name="Paths")

    # Widest first (see PATH_LINE), so overlapping paths all stay visible.
    for name in sorted(routes, key=lambda p: -PATH_LINE[p][0]):
        route = routes[name]
        label, colour = PATH_STYLE[name]
        width, dash = PATH_LINE[name]
        folium.PolyLine(
            path_latlon(data.G, name, route),
            color=colour, weight=width, opacity=0.85, dash_array=dash,
            tooltip=f"{label}: {route.length_m / 1000:.2f} km",
        ).add_to(layer)

    # Start and end markers.
    # Icons are Font Awesome ("fa"): folium 1.0 no longer ships the old default set.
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
    """One line telling the user what to do next."""
    if st.session_state["start"] is None or st.session_state["end"] is None:
        return "Search for a start and a destination, or pick a demo trip in the sidebar."
    return ("Click on the map to add a fake incident at the nearest corner. "
            "The paths that avoid incidents will re-route around it.")


def page_style() -> None:
    """The extra touches of the design that the theme file can't do: the
    background picture, a see-through sidebar, the gold "Find routes" button,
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
    [data-testid="stBaseButton-primaryFormSubmit"] {{
        background: linear-gradient(180deg, #F3D28E 0%, #D7A243 100%);
        color: #1B1406; border: none; font-weight: 600;
    }}
    [data-testid="stBaseButton-primaryFormSubmit"]:hover {{ filter: brightness(1.07); color: #1B1406; }}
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
    '<path d="M15 6 L23 9 V16 C23 21.5 19.6 25.6 15 27.9 Z" fill="#E7B85C"/>'
    '</svg>'
)


def main() -> None:
    """Page layout: sidebar (search boxes, demo trips, resets) -> paths ->
    map (a click adds a fake incident) beside the paths' summary and table."""
    st.set_page_config(page_title=APP_NAME, layout="wide")
    page_style()
    st.sidebar.markdown(f'<div class="sw-brand">{SHIELD_SVG}{APP_NAME}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sw-eyebrow">{EYEBROW}</div>', unsafe_allow_html=True)
    st.title("Safer night walking routes in Ottawa")

    data = load_resources()
    init_state()
    # ---- Sidebar: search at the top, then demo trips and resets -----------
    search_boxes(data.G)
    st.sidebar.divider()
    preset_trip_picker(data.G)
    st.sidebar.button("Clear trip", on_click=_clear_trip, icon=":material/delete:")

    st.sidebar.divider()
    st.sidebar.subheader(":material/warning: Fake incidents")
    st.sidebar.caption(f"{len(data.incidents)} added. Click on the map to add one.")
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

    # A message left by the last click or search (e.g. "too far from a street").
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
        node = snap_point(data.G, *click)
        if node is None:
            st.session_state["message"] = TOO_FAR_MESSAGE
        else:
            add_incident(data, node)
        st.rerun()


def _clear_trip() -> None:
    """Button callback: forget the start and end, the demo trip choice and
    what's typed in the search boxes."""
    st.session_state["start"] = st.session_state["end"] = None
    st.session_state["start_label"] = st.session_state["end_label"] = None
    st.session_state["from_text"] = st.session_state["to_text"] = ""
    st.session_state["preset"] = NO_PRESET


if __name__ == "__main__":
    main()
