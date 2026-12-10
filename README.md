# Safer Night Walking Routes in Ottawa

COMP 3106 (Introduction to AI) term project, Fall 2026.

A night-time walking route planner for Ottawa. Pick a start and an end point, and it uses **A\* search** to find routes that trade a little extra walking for streets that are **better lit, less isolated and have fewer past incidents**, using either past crime counts or a **machine-learning risk model**.

You may have this project in one of two ways: as the **submitted zip folder** or from the **GitHub repository**. Follow steps 1 to 3 below; step 1 is different for each. For what the project does, how it works and the results, see [About the project](#about-the-project).

---

## 1. Get the project and its data

### If you have the submitted zip folder

1. Unzip it, and open a terminal **inside the unzipped folder** (the one containing this README).
2. Nothing else to download: the zip already contains the data.

   ```
   data/processed/
   ├── street_graph_demo.graphml    the street map with safety numbers (for the demo app)
   ├── node_risk_demo.parquet       the ML model's risk for every intersection (for the demo app)
   └── crime_clean.parquet          cleaned crime records (the app's intersection names)
   results/                         every result table used in the report (see results/README.md)
   ```

   These three files run the demo app. To re-run the evaluation, rebuild the data with [section 4](#4-rebuild-everything-from-the-raw-data-optional).

Go to **step 2**.

### If you are using the GitHub repository

GitHub does **not** hold the data: the map files are over GitHub's 100 MB file limit, so `data/` and `results/` are kept out of Git. Get the code, then download the three files the demo needs:

1. Clone the repository and go into it:

   ```bash
   git clone https://github.com/Harleen1kaurH/AI_RoutePlanner.git
   cd AI_RoutePlanner
   ```

2. Download **`data.zip`** (about 42 MB) from **[this Google Drive folder](https://drive.google.com/drive/folders/1mWgwWgNypZ0ZUxI_n6rlwE_v-xBAb7oa?usp=sharing)**. It contains three files:

   | File | Size | What it is |
   |---|---|---|
   | `street_graph_demo.graphml` | 323 MB | The street map of Ottawa with the safety numbers on every street (length, darkness, isolated, past crimes) |
   | `node_risk_demo.parquet` | 2.4 MB | The ML model's risk for every intersection |
   | `crime_clean.parquet` | 4.8 MB | Cleaned crime records; the app uses only the intersection names for its map labels |

3. Unzip `data.zip` and put the three files into the folder **`data/processed/`** (not `data/`), with exactly these names. Create the `processed` folder if it doesn't exist:

   ```
   AI_RoutePlanner/
   └── data/
       └── processed/
           ├── street_graph_demo.graphml
           ├── node_risk_demo.parquet
           └── crime_clean.parquet
   ```

These three files run the demo. To re-run the evaluation as well, rebuild the data with [section 4](#4-rebuild-everything-from-the-raw-data-optional). The result tables used in the report are in `results/` of the submitted zip.

---

## 2. Set up Python (both cases)

Requires **Python 3.10 or newer**. In a terminal, inside the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # the libraries (pandas, osmnx, scikit-learn, streamlit, ...)
pip install -e .                   # installs our own code (src/saferoutes) so "import saferoutes" works
```

`requirements.txt` lists the libraries; `pyproject.toml` describes our package for the `pip install -e .` step. Both steps are needed.

Check the setup with the tests (about 20 seconds, no data needed):

```bash
pytest
```

---

## 3. Run the demo

With the virtual environment active, from the project folder:

```bash
streamlit run app/streamlit_app.py
```

Your browser opens the app. **The first start takes a few minutes**: the app reads the map and saves a faster copy (`data/processed/street_graph_demo.pickle`, about 120 MB). Every later start takes only seconds.

Click a start point and an end point on the map, or pick a demo trip in the sidebar. The app draws the three paths and explains how each compares with the shortest one. Switch the click to "Adds an incident" to add a fake incident and watch the paths re-route.

If the app says the ML risk was not loaded, `node_risk_demo.parquet` is missing or comes from a different map build; the app then uses past crime counts instead.

---

## 4. Rebuild everything from the raw data (optional)

Use this to reproduce every step yourself. It needs about **1.6 GB** of free disk space (450 MB raw data + 1.1 GB processed files) and takes roughly **1 to 1.5 hours** of computing in total on a recent laptop, plus the downloads.

### Step 0: download the raw data (by hand, about 10 minutes)

Download the four City of Ottawa / Ottawa Police files into **`data/raw/`** (crime, street lights, bus stops, calls for service; about 250 MB). **See [`data/README.md`](data/README.md)** for the download link of each file and the exact name to save it under.

### Steps 1 to 6: run the scripts in this order

With the virtual environment active, from the project folder:

| Step | Command | What it does | Time (approx.) | Main output |
|---|---|---|---|---|
| 1 | `python scripts/00_download_osm.py --venues --areas` | Downloads the study area, the OpenStreetMap walking network, bars and land areas (needs internet) | 10–15 min | `data/raw/osm_walk_raw.graphml` (210 MB) and 3 small files |
| 2 | `python scripts/01_prepare_data.py` | Phase 1: cleans crime, lights, bus stops, calls and bars, and cuts them to the study area | 2–5 min | `data/processed/*_clean.parquet`, `results/cleaning_report.csv` |
| 3 | `python scripts/02_build_graph.py` | Phase 2: builds the street graph, snaps crimes to intersections, puts safety numbers on every street | 10–20 min | `street_graph_eval.graphml` and `street_graph_demo.graphml` (323 MB each) |
| 4 | `python scripts/03_train_model.py --final-test` | Phase 3: builds the training table, trains and checks the models, scores the test period once, saves risk per intersection | 15–25 min | `node_risk_eval.parquet`, `node_risk_demo.parquet`, `results/model_scores.csv`, `results/test_scores.csv` |
| 5 | `python scripts/04_evaluate_routes.py` | Phase 6 and the decision gate: the three routes on 100 random trips, graded on real Oct–Dec 2025 crimes; checks A* against Dijkstra | 5–10 min | `results/route_summary.csv`, `results/decision_gate.csv` |
| 6 | `streamlit run app/streamlit_app.py` | The demo app (first start a few minutes, see step 3) | — | — |

Each script saves its output, so a later step never redoes an earlier one. If a step stops, fix the problem and re-run only that step.

### Optional: the tuning and comparison scripts

The chosen weights are already saved in `src/saferoutes/config.py`, so these are needed only to check how they were picked. Run them after step 4:

| Command | What it does | Time (approx.) |
|---|---|---|
| `python scripts/tune_weights.py` | Grid search for the shared weights of Routes 2 and 3 on 100 practice trips | 15–30 min |
| `python scripts/tune_presets.py` | Picks the weights of the "Fewest past incidents" and "Best lit" paths | 10–20 min |
| `python scripts/compare_presets.py` | Compares the user paths (counts vs ML) on the Phase 6 trips | about 5 min |
| `python scripts/diagnose_presets.py` | Counts test-period crimes at the corners each path walks through | about 5 min |

Times are estimates from our runs on a MacBook; they vary with the computer and the internet connection.

---

## About the project

![The demo app: three paths from Carleton University to Lansdowne Park](docs/demo.png)

*The demo app (Ottawa SafeWalk): a trip from Carleton University to Lansdowne Park. The map shows the **Shortest**, **Fewest past incidents** and **Best lit** paths, and the panel compares each with the shortest one (length, extra distance, past incidents, % lit, isolated metres). Switching the click to "Adds an incident" adds a fake incident, and the paths re-route around it.*

### The problem
Navigation apps give the shortest walk. At night, many people would rather take a slightly longer route along lit, busy streets than a dark park path or back lane. This project uses Ottawa's open data to make that choice with evidence: police-reported crime since 2018, every City-maintained street light, OC Transpo stops, police calls for service, and the OpenStreetMap walking network.

### How it works
The project is a chain of phases. Each phase saves files that the next one reads:

| Phase | What it does | Code |
|---|---|---|
| 1. Data | Cleans crime, lights, stops, calls and bars; keeps night-time crimes against the person as the target | `data_pipeline.py` |
| 2. Street graph | Builds the walking map (103,925 intersections, 337,740 street segments), snaps crimes to intersections, and gives every street a **crime score**, **darkness** and **isolated** value | `street_graph.py` |
| 3. Risk model | Trains a gradient-boosting model to predict, for every intersection, the chance of a night-time crime against the person in the next 3 months | `risk_model.py` |
| 4–5. Routing | A\* (hand-written) with the cost `length × (1 + w_crime·crime + w_dark·darkness + w_isolated·isolated)`; weights tuned on practice trips | `routing.py`, `tuning.py` |
| 6. Evaluation | 100 random trips, graded on real crimes from Oct–Dec 2025 that the system never saw; A\* checked against Dijkstra on every route | `evaluation.py` |
| 7. Demo | Streamlit map: click two points, see three paths, add an incident and watch the paths re-route | `app/` |

### The routes
- **For the evaluation:** Route 1 *Shortest*, Route 2 *Safer (past crime counts)*, Route 3 *Safer (ML risk)*. Routes 2 and 3 use the same formula and weights and differ only in the crime number, so the comparison is fair.
- **In the app:** *Shortest*, *Fewest past incidents* and *Best lit*, each with a sentence comparing it with the shortest path (e.g. "25% more of the path length is lit, for 8% more walking").

### Glossary

| Term | Meaning |
|---|---|
| **Night** | 6 pm to 6 am. |
| **Crime against the person** | Assault, robbery, sexual offences and similar. Night-time crimes against the person are what the model predicts and what routes are graded on. |
| **Intersection (corner, node)** | A point where streets meet. The police place every crime at the nearest intersection, so all crime numbers are per intersection. |
| **Street (edge)** | The piece of street between two intersections. |
| **crime_score** | A street's past night crimes (average of its two intersections) ÷ the average over all streets: 1 = a typical street, 3 = three times as many. Capped at 25. |
| **model_risk_score** | The same, built from the ML model's predicted chances instead of past counts. |
| **darkness** | 0 for a street with at least 3 street lights per 100 m, up to 1 for a street with none. |
| **isolated** | 1 for paths, tracks, steps, alleys, parking aisles, driveways, off-street footways and underpasses; otherwise 0. |
| **Cut-off date** | The "today" of one row of model data: features use only data before it; the label is whether a crime happened in the 3 months after it. |
| **Test period** | October to December 2025: held back from building routes and training the model, and used once to grade them. |
| **AUC / PAI** | How well a score ranks future crime locations: AUC 0.5 = random, 1 = perfect; PAI at 5% = how many times more crime than average the riskiest 5% of intersections hold. |
| **Calibrated** | The model's chances are honest: when it says 2%, about 2% happens. |
| **Map ID** | A fingerprint of the street graph, stored in every file keyed by intersection, so files from a different map build are refused. |

### Main results
- **The ML model predicts much better than counting past crimes** (test period Oct–Dec 2025): AUC 0.978 vs 0.750, and the riskiest 5% of intersections hold 17.5× their share of crime vs 12.2×, with non-overlapping 95% confidence ranges; its probabilities are well calibrated.
- **Safer routes are clearly better lit and less isolated:** about 80% less isolated walking and 10 points more of the route lit, for under 10% extra distance.
- **They avoid the intersections where crime later happened:** counting the later crimes at the intersections each path walks through, the *Fewest past incidents* path passed about 76% fewer than the shortest path, for about 8% more walking.
- **Better prediction did not make safer routes:** routes using the ML risk and routes using counts passed about the same number of later crimes, because both flag the same high-crime intersections. The app uses the ML risk (team decision); the evaluation's pre-set rule made Route 2 the default.

All numbers come from the tables in `results/` (made by the scripts in section 4; included in the submitted zip). **See [`results/README.md`](results/README.md)** for what each table holds and which script makes it.

### Project structure

```
AI_RoutePlanner/
├── README.md            this file: setup, overview
├── requirements.txt     Python libraries
├── pyproject.toml       makes src/saferoutes installable (pip install -e .)
├── src/saferoutes/      the project's code, one module per phase  → see src/README.md
├── scripts/             one script per phase, run in order (section 4)
├── app/                 the Streamlit demo (streamlit_app.py, app_config.py, background image)
├── tests/               automated tests (pytest), no data needed
├── data/                raw downloads and processed files (not in Git)  → see data/README.md
├── results/             tables made by the scripts (not in Git)  → see results/README.md
├── docs/                images for this README (demo screenshot)
└── .streamlit/          the app's colours and fonts
```

| For details on | Read |
|---|---|
| What each module does, what it reads and writes, and how the modules connect | **[`src/README.md`](src/README.md)** |
| Where to download each raw file, the exact file names, and notes on the data | **[`data/README.md`](data/README.md)** |
| What each result table holds and which script makes it | **[`results/README.md`](results/README.md)** |

### Limitations
Crimes are placed at intersections by the police, so mid-block risk is not visible. Reported crime reflects policing and reporting patterns, not true risk. The model covers night-time only, and the lighting data covers City-maintained lights only. The app compares routes; it does not label any area as dangerous.

## Data sources

- Crime, calls for service: Ottawa Police Service Community Safety Data Portal
- Street lights: City of Ottawa Open Data
- Bus stops: OC Transpo / City of Ottawa Open Data
- Streets, bars and land areas: © OpenStreetMap contributors (ODbL)
