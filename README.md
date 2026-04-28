# Air Traffic Data Mining Project

Portfolio-ready data mining project on airport traffic analytics, with reproducible scripts and notebook workflow.

Main topics:
- exploratory analysis of passenger traffic over time
- time-series decomposition for airline demand patterns
- KMeans clustering on airline yearly passenger profiles

## Project structure

```text
PROGETTO DATA MINING/
|-- scripts/
|   |-- air_traffic_analysis.py
|   `-- airline_kmeans_clustering.py
|-- notebooks/
|   |-- air_traffic_data_mining.ipynb
|   |-- plot_kmeans.ipynb
|   `-- air_traffic_data.csv
|-- data/
|   `-- raw/
|       |-- air_traffic_data.csv
|       `-- .gitkeep
|-- docs/
|   |-- report/
|   |   `-- proscia_dm_745809.pdf
|   `-- archive/
|-- outputs/
|   `-- figures/
|       `-- .gitkeep
|-- requirements.txt
|-- .gitignore
`-- README.md
```

## Setup

### Windows (PowerShell)

```powershell
cd "C:\Users\r.proscia\VS_Projects\PROGETTI ACCADEMICI\PROGETTO DM\PROGETTO DATA MINING"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
cd /path/to/PROGETTO_DATA_MINING
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run scripts

### 1) Airline time-series analysis

```bash
python scripts/air_traffic_analysis.py --data data/raw/air_traffic_data.csv --airline "United Airlines" --out-dir outputs/figures
```

Outputs:
- `passenger_count_timeseries.png`
- `seasonal_decomposition_additive.png`
- `passenger_count_first_difference.png`

### 2) KMeans clustering

```bash
python scripts/airline_kmeans_clustering.py --data data/raw/air_traffic_data.csv --clusters 4 --out-dir outputs/figures
```

Outputs:
- `airline_clusters.csv`
- `elbow_plot.png`

## Notebooks

Launch Jupyter:

```bash
jupyter notebook
```

Open:
- `notebooks/air_traffic_data_mining.ipynb`
- `notebooks/plot_kmeans.ipynb`

Note: notebooks are currently using local relative reads; compatibility dataset copy is included as `notebooks/air_traffic_data.csv`.

## Suggested GitHub repo name

`air-traffic-data-mining-clustering`

## Suggested first commit message

`Initial commit: air traffic data mining project with reproducible analysis and clustering scripts`

