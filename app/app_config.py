"""Settings for the demo app (app/streamlit_app.py).

Everything we might want to change about the page lives here: demo trips,
where the map opens, what a map click does, the paths' names and colours, and
the page's name, line and background picture. The page's colours and fonts
are in .streamlit/config.toml. The team's project settings (data paths,
dates, routing weights) stay in src/saferoutes/config.py.
"""

from __future__ import annotations

from pathlib import Path

from saferoutes import config

# The three user paths, keyed as in routing.user_routes.
PathName = str   # "shortest", "fewest_incidents" or "best_lit"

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
NO_PRESET: str = "None (click on the map)"

# What a click on the map does, chosen with the switch in the sidebar.
# The switch stays where the user puts it.
CLICK_MODES: dict[str, str] = {
    "pick": "Picks start / end",
    "incident": "Adds an incident",
}

# Naming a clicked start/end after nearby streets (shown in the sidebar).
# Two sources: the corner names in the City's records (the "intersection"
# column of crime_clean.parquet, e.g. "BANK ST, SOMERSET ST"), which cover
# downtown, where the walking graph has only unnamed sidewalks; and the named
# roads of the graph, which cover the suburbs.
#   a known corner within CORNER_NAME_M   -> "Bank St & Somerset St"
#   two named roads within STREET_CORNER_M -> "Castlefrank Road & Katimavik Road"
#   else the nearest within STREET_NEAR_M -> "near ..."
CORNER_NAME_M: float = 40.0
STREET_CORNER_M: float = 30.0
STREET_NEAR_M: float = 150.0
# Street types used for names: roads people know (not sidewalks, park paths,
# parking lanes or indoor corridors, whose names read oddly as an address).
NAMED_ROAD_TYPES: set[str] = {
    "motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
    "residential", "living_street", "pedestrian",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
}

# How many fake incidents one click on the map adds at the nearest
# intersection (passed to routing.add_incident). Click again to add more.
INCIDENTS_PER_CLICK: int = 1

# Name and colour of each path, as shown on the page (table headings, legend,
# map tooltips). The keys are the team's (routing.user_routes). All solid lines:
#   Shortest     blue   (blue means fast)
#   Fewest Past  green  (green means safe)
#   Best Lit     yellow (the colour of street light)
PATH_STYLE: dict[PathName, tuple[str, str]] = {
    "shortest": ("Shortest Path", "#3B82F6"),                       # blue
    "fewest_incidents": ("Fewest Past Incidents Path", "#22C55E"),  # green
    "best_lit": ("Best Lit Path", "#FACC15"),                       # yellow
}
# Line width of each path, in pixels. Drawn widest first, so where paths
# share streets all of them stay visible (a thin line on top of a wide one).
PATH_WIDTH: dict[PathName, int] = {
    "shortest": 8,
    "fewest_incidents": 5,
    "best_lit": 3,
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
