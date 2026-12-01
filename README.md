# Penang Public Transport Analysis System

A decision support dashboard for exploring public transport access across Penang Island and Seberang Perai. It combines bus stop, walking network, population, destination, socioeconomic and LinkBike data to help users compare areas and investigate possible improvements.

The application is built with Python and Streamlit. It reads project datasets from a PostgreSQL database; the supplied files in `data/` are the source copies used to populate that database.

## What you can do

- Explore estimated resident access to RapidPenang bus stops using a 400 m walking route (about five minutes on foot).
- Compare mukims using a Transport Accessibility Index (TAI) made from four equally weighted access measures.
- View clusters of mukims with similar indicator profiles.
- Explore how DUN level population and median income relate to TAI.
- Check potential walking connections between bus stops and LinkBike stations.
- Simulate adding candidate bus stops and compare estimated access before and after.
- Review priority mukims, candidate sites, and places that remain beyond the modelled walking threshold.
- Filter tables, inspect interactive maps, and download results where an export control is shown.

## Requirements

- Python 3.10 or newer is recommended.
- PostgreSQL 13 or newer, running locally or reachable over the network.
- The project data in `data/`.

This repository does not currently include a complete Python dependency lock or `requirements.txt`. The application imports Streamlit, pandas, GeoPandas, NetworkX, NumPy, Shapely, Folium, SciPy, scikit-learn, Pillow, Rasterio, OSMnx and PyProj. Install compatible releases of these packages in your Python environment before launching. The database driver is listed separately in `requirements-db.txt`.

## Installation and first run

Follow these steps from the repository root.

1. Create and activate a Python environment. In Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install streamlit pandas geopandas networkx numpy shapely folium scipy scikit-learn pillow rasterio osmnx pyproj
python -m pip install -r requirements-db.txt
```

If PowerShell blocks activation, use the activation command for your shell, or run `.venv\Scripts\python.exe` directly.

2. Create a PostgreSQL database named `penang_transit_dss` (or choose another name) and a user with permission to create schemas and tables and insert data.

3. Copy the example settings file:

```powershell
Copy-Item .env.example .env
```

4. Open `.env` in a text editor and enter the connection settings. The database name must match the database created in step 2.

```dotenv
PGHOST=localhost
PGPORT=5432
PGDATABASE=penang_transit_dss
PGUSER=postgres
PGPASSWORD=your_postgres_password
```

5. Start PostgreSQL. From the repository root, import the project data:

```powershell
python src/migrate_to_postgres.py
```

The importer creates the `dss_data` schema and imports supported CSV, GeoJSON, raster, GraphML and text files found under `data/`. It skips HTML files. It is safe to run again when refreshing the database. Keep `.env` private; it is excluded from Git.

6. Start the dashboard:

```powershell
python -m streamlit run src/app.py
```

7. Open the local address printed in the terminal, usually `http://localhost:8501`. Leave the terminal running while using the dashboard. To stop the app, return to the terminal and press **Ctrl+C**.

## Using the dashboard

For every page, use the navigation buttons in the left sidebar to open it. Most filter changes refresh the page automatically. Interactive maps can be zoomed and panned; use the map's layer control when available. Expand a section such as **View selected area coverage data** to inspect its table. Some tables have built-in column filters and some pages provide a download button near the page title.

### 1. Coverage Analysis

1. Open **Coverage Analysis** in the sidebar.
2. Choose a **District**. Leave it at **All districts** to compare the whole state.
3. Choose a **Mukim / Bandar area**, or leave **All areas** to keep all areas in the selected district.
4. Turn **Show bus stop markers** on or off to simplify the map.
5. Read the summary cards for assessed population, population within and beyond 400 m, and overall coverage. Use the map colours to compare areas; grey means population grid values are unavailable.
6. Expand **View selected area coverage data** for area-level counts and percentages.

The estimates use population grids and walking-network distances; they do not identify individual residents.

### 2. TAI Rankings

1. Open **TAI Rankings**.
2. Review the overall score summary and map. Higher TAI means stronger relative access in this study.
3. Use the **Show bus stop markers** checkbox to toggle stop dots on the map.
4. Scroll to **Area rankings** and compare the score, rank, category and component indicators. Rank 1 is the highest TAI.
5. Expand **How the TAI indicators relate** to read how the measures contribute.

TAI is a 0–1 index, not a percentage. Low, Medium and High are relative categories calculated from these results, not official service standards.

### 3. Clustering

1. Open **Clustering**.
2. Compare the counts for the Low, Medium and High TAI groups and the average indicator profile chart.
3. Use **Show bus stop markers** to add or remove stop locations from the cluster map.
4. Review the area results table to see each mukim's assigned group.
5. Expand **Why use three clusters?** for context on the grouping.

Clusters describe similarities in this dataset and are not official area ratings.

### 4. Socioeconomic Correlation

1. Open **Socioeconomic Correlation**.
2. Read the summary values for the number of DUNs and correlations between TAI and income or population.
3. Use the scatterplots to inspect each DUN. A dot higher on the chart has a higher TAI; its horizontal position shows income or population.
4. Scroll to the DUN results table to compare named constituencies and values.

Spearman's rho describes whether two measures tend to rise or fall together. It does not show that one causes the other.

### 5. LinkBike Connections

1. Open **LinkBike Connections**.
2. Set **Walking connection distance** to 300 m, 400 m or 500 m. This is the maximum modelled walking route for a stop and station to count as near.
3. Review the summary cards and map colours for stations with or without a nearby stop and bus stops with or without a nearby station.
4. Turn on **Show all bus stops across Penang** if you want to see stops outside the immediate connections.
5. Review the two gap lists. Select a row to locate that bus stop or station on the map. Use the table filter where available to find a name.
6. Scroll down to inspect the resident access zones and destination context.

A nearby station represents potential access. This analysis does not measure bike use, trips or confirmed transfers.

### 6. Scenario Simulation

1. Open **Scenario Simulation**.
2. Under **Choose a Low or Medium access area**, select a mukim. The list is limited to areas with usable population coverage.
3. Review **Suggested places to check** and the focused map. The ranked list shows estimated residents and key places that may gain access.
4. In **Choose proposed stop sites**, keep the top-ranked site or add and remove sites from the selection.
5. Check the **BEFORE** and **AFTER** panels, then select **Run simulation**.
6. Review the recalculated TAI, population coverage and newly reachable destinations. Compare the result for the selected set of proposed stops with the current baseline.

Candidate points are examples generated from the analysis. They have not been confirmed as safe, feasible or suitable locations.

### 7. Recommendations

1. Open **Recommendations**.
2. Review **Priority mukims**, sorted to highlight lower TAI areas. Expand the full list if shown.
3. In **Suggested bus-stop locations**, choose a mukim and select **Find possible locations**.
4. Compare ranked sites and estimated residents or key places that may gain access. Use the map and table to inspect the candidates.
5. If a scenario has been run, review **Latest tested scenario** for its summary. Scroll further for key places still beyond a short walk and the LinkBike check.

These recommendations bring together modelled results to help users decide what to investigate. They do not make automatic siting decisions.

## Data and interpretation

The project contains source and processed data under `data/raw/` and `data/processed/`. The dashboard's results depend on those inputs and on the database import being current. Keep the source files available when setting up a new copy of the project.

Walking access is calculated over the available pedestrian network, so it can differ from straight-line distance or a person's actual route. A 400 m network distance is used as an approximate five-minute walk in the dashboard. Population figures are estimates based on gridded data, and destination and stop locations can have incomplete or imperfect geocoding. Check the underlying assumptions and local conditions before using results for service or infrastructure decisions.

The project includes analysis and checking scripts in `src/`. The dashboard entry point is `src/app.py`; `src/migrate_to_postgres.py` imports data into PostgreSQL. Other scripts support data preparation, network analysis and quality checks and are not required for the normal dashboard launch.

## Troubleshooting

- **Missing `.env` values:** Copy `.env.example` to `.env` and fill in `PGHOST`, `PGDATABASE`, `PGUSER` and `PGPASSWORD`.
- **PostgreSQL connection error:** Confirm the server is running, the database exists, and host, port, user and password are correct.
- **Dataset not imported:** Run `python src/migrate_to_postgres.py` from the project root and check its output for import errors.
- **Missing Python module:** Activate the intended environment and install the package named in the error. The database adapter is installed by `requirements-db.txt`.
- **Port 8501 already in use:** Start Streamlit on another port, for example `python -m streamlit run src/app.py --server.port 8502`.

## Repository layout

```text
src/                   Dashboard, analysis, migration and data-check scripts
data/raw/              Source datasets
data/processed/        Prepared datasets used by the analysis
.env.example           PostgreSQL configuration template
requirements-db.txt    PostgreSQL Python driver
```
