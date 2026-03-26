# Supply Chain AI

An Intelligent Demand Forecasting and Adaptive Optimization Framework for Multi-Objective Supply Chain Selection.

Built with **Python + Flask** — no external database, no Docker, no configuration files. All data lives in temporary in-memory storage and resets cleanly when the server restarts.

---

## What It Does

| Feature | Description |
|---|---|
| **CSV Upload** | Upload your own demand history CSV and see a live preview of your real data |
| **Demand Forecasting** | Trains a Random Forest model on your uploaded data and forecasts future demand |
| **Multi-Objective Optimization** | Finds Pareto-optimal supplier + route combinations across cost, delivery time, carbon emissions, and service level |
| **Smart Query** | Predict demand for any future month, or get a logistics recommendation for any demand quantity |
| **RL Agent** | Q-Learning agent that makes adaptive supply chain decisions based on IoT sensor conditions |
| **IoT Simulator** | Simulated live sensor data — temperature, humidity, GPS coordinates, traffic level |
| **Dashboard** | All results combined in a single view |

---

## Requirements

- **Python 3.10 or higher**
- **pip** (included with Python)

No database. No Redis. No Docker. No environment variables required.

---

## Installation

### 1. Get the project

```bash
git clone <your-repo-url>
cd supply-chain-app
```

Or simply download and extract the ZIP, then open a terminal inside the `supply-chain-app/` folder.

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**macOS / Linux:**
```bash
source venv/bin/activate
```

**Windows (Command Prompt):**
```cmd
venv\Scripts\activate
```

**Windows (PowerShell):**
```powershell
venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

This installs:

| Package | Version | Purpose |
|---|---|---|
| `flask` | >=2.3.0 | Web framework and routing |
| `numpy` | >=1.24.0 | Numerical computing |
| `pandas` | >=2.0.0 | CSV parsing and data manipulation |
| `scikit-learn` | >=1.3.0 | Random Forest forecasting model |
| `matplotlib` | >=3.7.0 | Chart utility support |
| `plotly` | >=5.15.0 | Interactive charts rendered in the browser |
| `pymoo` | >=0.6.0 | Multi-objective optimization support |

---

## Running the App

```bash
python app.py
```

Open your browser and visit:

```
http://localhost:5000
```

**Custom port:**

```bash
# macOS / Linux
PORT=8080 python app.py

# Windows (Command Prompt)
set PORT=8080 && python app.py

# Windows (PowerShell)
$env:PORT=8080; python app.py
```

---

## How to Use

### Step 1 — Upload Your Data

Go to **Upload** in the nav bar. You have two options:

**Option A — Your own CSV file:**
1. Click "Choose File" and select your `.csv`
2. Click "Upload & Forecast"
3. A live preview appears showing your actual data: row count, date range, min/max/avg demand, detected columns, and the first 5 rows — confirming the app read your real file

**Option B — Synthetic dataset:**
Click "Use Synthetic Data" to auto-generate 10 years of realistic monthly demand with seasonal patterns, noise, and a growth trend.

Your CSV must contain at least these two columns:

```
date,demand
2023-01-01,145.2
2023-02-01,162.8
2023-03-01,138.5
```

Optional columns (if present, they are stored but not required for forecasting):
`region`, `cost`, `delivery_time`

A ready-to-use sample CSV can be downloaded directly from the Upload page.

---

### Step 2 — Run the Forecast

Go to **Forecast**. The app trains a 100-tree Random Forest Regressor on your data and shows:

- An interactive chart comparing actual vs predicted demand
- RMSE and MAPE accuracy metrics from the test split
- A table of future predicted demand (default: 12 months ahead, adjustable up to 24)
- A status banner confirming whether the model was trained on your uploaded CSV or synthetic data

---

### Step 3 — Optimize Logistics

Go to **Optimize**. Using the first forecasted demand value (or a custom amount you type in), the optimizer:

- Evaluates all 25 supplier × route combinations
- Identifies the Pareto front — solutions where no single objective can improve without worsening another
- Recommends the best balanced combination with full metrics

---

### Step 4 — Smart Query

Go to **Predict** in the nav bar. This is the interactive prediction feature — no CSV upload needed on this page.

**Demand Forecast Query tab:**
- Select a month and year (e.g., August 2027)
- Click "Predict Demand"
- The trained model iteratively forecasts forward and returns the predicted demand for that exact period
- If no model is trained yet, it auto-trains on synthetic data instantly

**Logistics Optimizer tab:**
- Enter any demand quantity between 10 and 5,000 units
- Click "Find Best Option"
- The Pareto optimizer returns the recommended supplier, route, cost, delivery time, carbon emissions, and service level
- A full table of all Pareto-optimal alternatives is shown below the recommendation

---

### Step 5 — RL Agent

Go to **RL Agent**. A Q-Learning agent trains across 300 episodes against a simulated supply chain environment. It outputs:

- The best supplier and route decision for the current system state
- The expected reward value
- Training reward history chart

You can manually override the demand level, traffic condition, and supplier availability to see how the agent adapts.

---

### Step 6 — Dashboard

Go to **Dashboard** for a single-page summary: forecast chart, Pareto optimization chart, RL reward history, and a live IoT snapshot — all in one view.

---

## Project Structure

```
supply-chain-app/
├── app.py                    # Main Flask app — all routes and request handling
├── requirements.txt          # Python package dependencies
├── README.md                 # This file
│
├── modules/
│   ├── forecasting.py        # Random Forest model, feature engineering, single-point prediction
│   ├── optimization.py       # Pareto multi-objective optimizer (5 suppliers × 5 routes)
│   ├── rl_agent.py           # Q-Learning reinforcement learning agent
│   └── iot_simulator.py      # Simulated IoT sensor data generator
│
├── utils/
│   └── chart_helpers.py      # Plotly chart builders for all pages
│
├── templates/
│   ├── base.html             # Shared layout, navbar, and Plotly CDN
│   ├── index.html            # Home / landing page
│   ├── upload.html           # CSV upload with AJAX live preview
│   ├── forecast.html         # Forecast results with data source banner
│   ├── optimization.html     # Pareto optimization results
│   ├── predict.html          # Smart Query — demand prediction + logistics optimizer
│   ├── rl_simulation.html    # RL agent simulation and decisions
│   ├── iot.html              # IoT sensor dashboard
│   └── dashboard.html        # Combined overview of all modules
│
└── static/
    └── css/
        └── style.css         # All application styles
```

---

## Storage — No Database

All data is held in a single Python dictionary in server memory:

```python
storage = {
    "dataset":         None,   # pandas DataFrame loaded from your CSV
    "dataset_source":  None,   # "uploaded" or "synthetic"
    "dataset_stats":   None,   # Row count, date range, min/max/avg demand
    "forecast_result": None,   # Output from the Random Forest model
    "opt_result":      None,   # Pareto optimization output
    "rl_result":       None,   # RL agent simulation output
    "rl_qtable":       None,   # Trained Q-table (reused across requests)
    "iot_history":     None,   # 24-hour simulated IoT history
    "iot_snapshot":    None,   # Most recent IoT sensor reading
}
```

The trained Random Forest model object is also kept in memory inside `modules/forecasting.py` so single-point predictions work without retraining.

**Key behaviours:**
- No setup required — zero configuration, zero files written to disk
- Uploading a new CSV replaces all stored data and clears cached model results
- Restarting the server wipes everything — you start completely fresh
- All browser tabs share the same in-memory state (single server process)
- Designed for local / single-user use; not intended for concurrent multi-user production

---

## Available Routes

| Method | Route | Description |
|---|---|---|
| `GET` | `/` | Home page |
| `GET/POST` | `/upload` | Dataset upload page |
| `GET/POST` | `/forecast` | Demand forecast results |
| `GET/POST` | `/optimization` | Pareto optimization results |
| `GET/POST` | `/predict` | Smart Query — demand prediction and logistics optimizer |
| `GET/POST` | `/rl-simulation` | RL agent training and decision |
| `GET` | `/iot` | IoT sensor dashboard |
| `GET` | `/dashboard` | Combined full dashboard |
| `GET` | `/sample-csv` | Download a sample CSV file |
| `POST` | `/sc/upload-ajax` | JSON: upload CSV, returns data preview stats |
| `POST` | `/sc/run-all` | JSON: run full pipeline, returns summary |
| `POST` | `/sc/optimize` | JSON: optimize for a custom demand value |
| `POST` | `/sc/rl-decide` | JSON: get RL agent decision for a given state |
| `GET` | `/sc/iot-refresh` | JSON: fetch a fresh simulated IoT snapshot |

---

## Troubleshooting

**`ModuleNotFoundError` on startup**
Make sure your virtual environment is activated, then run:
```bash
pip install -r requirements.txt
```

**Port 5000 is already in use**
```bash
PORT=8081 python app.py
```
On macOS Monterey and later, port 5000 is used by AirPlay. Use port 8080 or 8081 instead.

**CSV upload shows a validation error**
Your CSV must have a `date` column (format `YYYY-MM-DD`) and a `demand` column (numeric). Download the sample CSV from the Upload page and use it as a template.

**Forecast or prediction gives unexpected numbers**
The model trains from scratch on every visit to the Forecast page. Accuracy improves with more historical data — at least 24 months is recommended for meaningful seasonal patterns.

**Page loads but charts do not appear**
Charts use Plotly loaded from a CDN. Make sure you have an internet connection, or download `plotly-2.27.0.min.js` and serve it locally from `static/js/`.

---

## Notes

- All ML output is computed from your real uploaded data — nothing in the results is hardcoded
- The supplier and route pool (5 suppliers, 5 routes) is defined in `modules/optimization.py` and can be edited to reflect your actual suppliers
- IoT sensor data is randomly simulated on every request — it does not connect to real hardware
- The RL Q-table persists in memory across page visits within a single server session; restarting the server resets it
- The app is intentionally stateless across restarts — built for exploration, prototyping, and demos
