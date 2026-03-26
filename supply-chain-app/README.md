# Supply Chain AI

> An Intelligent Demand Forecasting and Adaptive Optimization Framework for Multi-Objective Supply Chain Selection.

A Python + Flask web application that combines **machine learning**, **multi-objective optimization**, and **reinforcement learning** to help supply chain managers make smarter, data-driven decisions — from predicting future demand to selecting the best suppliers and routes.

No database. No Docker. No environment variables required. Just Python.

---

## Table of Contents

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Running the App](#running-the-app)
- [Usage Guide](#usage-guide)
- [Project Structure](#project-structure)
- [API Reference](#api-reference)
- [In-Memory Storage](#in-memory-storage)
- [Troubleshooting](#troubleshooting)
- [Notes](#notes)

---

## Features

| Module | Description |
|---|---|
| **CSV Upload** | Upload your own demand history or generate a realistic synthetic dataset |
| **Demand Forecasting** | Random Forest model trained on your data — outputs future demand with accuracy metrics |
| **Multi-Objective Optimization** | Pareto-front selection across cost, delivery time, carbon emissions, and service level |
| **Smart Query** | Predict demand for any future date, or get a logistics recommendation for any demand quantity |
| **RL Agent** | Q-Learning agent that makes adaptive supply chain decisions based on IoT sensor conditions |
| **IoT Simulator** | Simulated live sensor data — temperature, humidity, stock levels, GPS, traffic |
| **Dashboard** | All modules combined into a single overview page |

---

## Requirements

- **Python 3.10 or higher**
- **pip** (included with Python)

---

## Installation

### 1. Get the project

```bash
git clone <your-repo-url>
cd supply-chain-app
```

Or download and extract the ZIP, then open a terminal inside the `supply-chain-app/` folder.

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
| `plotly` | >=5.15.0 | Interactive browser-rendered charts |
| `pymoo` | >=0.6.0 | Multi-objective Pareto optimization |

---

## Running the App

```bash
python app.py
```

Open your browser and go to:

```
http://localhost:5000
```

**To use a custom port:**

```bash
# macOS / Linux
PORT=8080 python app.py

# Windows (Command Prompt)
set PORT=8080 && python app.py

# Windows (PowerShell)
$env:PORT=8080; python app.py
```

> **macOS Monterey and later:** Port 5000 is used by AirPlay Receiver. Use port 8080 or 8081 to avoid conflicts.

---

## Usage Guide

### Step 1 — Upload Your Data

Navigate to **Upload** in the top nav.

**Option A — Your own CSV file:**

Your CSV must have at minimum:

```
date,demand
2023-01-01,145.2
2023-02-01,162.8
2023-03-01,138.5
```

Optional extra columns (stored but not required for forecasting): `region`, `cost`, `delivery_time`

After uploading, a live preview confirms the app read your real data: row count, date range, min/max/avg demand, and the first 5 rows.

A ready-to-use sample CSV is available to download directly from the Upload page.

**Option B — Synthetic dataset:**

Click **"Use Synthetic Data"** to auto-generate 10 years of realistic monthly demand with seasonal patterns, trend, and noise.

---

### Step 2 — Run the Forecast

Go to **Forecast**.

The app trains a 100-tree Random Forest Regressor on your data and shows:

- An interactive chart of actual vs. predicted demand
- RMSE and MAPE accuracy metrics from the held-out test split
- A table of future forecasted demand (default: 12 months, adjustable up to 24)
- A banner confirming whether results come from your uploaded CSV or synthetic data

---

### Step 3 — Optimize Logistics

Go to **Optimize**.

Using the first forecasted demand value (or a custom amount you enter), the optimizer:

- Evaluates all 25 supplier × route combinations
- Identifies the Pareto front — solutions where no objective can improve without worsening another
- Recommends the best balanced combination with full metrics (cost, delivery time, emissions, service level)

---

### Step 4 — Smart Query

Go to **Predict**.

**Demand Forecast Query tab:**
- Select any future month and year
- The model forecasts forward iteratively and returns the predicted demand for that exact period
- If no model is trained yet, it auto-trains on synthetic data instantly

**Logistics Optimizer tab:**
- Enter any demand quantity (10–5,000 units)
- The Pareto optimizer returns the recommended supplier, route, cost, delivery time, carbon emissions, and service level
- A full table of all Pareto-optimal alternatives is displayed below the recommendation

---

### Step 5 — RL Agent

Go to **RL Agent**.

A Q-Learning agent trains across 300 episodes against a simulated supply chain environment. It outputs:

- The best supplier and route decision for the current system state
- The expected reward value
- A training reward history chart

You can manually override the demand level, traffic condition, and supplier availability to see how the agent adapts.

---

### Step 6 — IoT Monitor

Go to **IoT**.

Displays the latest simulated sensor readings from a virtual warehouse:
- Temperature, humidity, and stock levels
- GPS coordinates and traffic level
- The RL agent's recommended action based on the current sensor state (e.g., restock now, hold, reduce order)

Readings refresh on each page load.

---

### Step 7 — Dashboard

Go to **Dashboard** for a unified summary of all modules:
- Forecast chart
- Pareto optimization results
- RL reward history
- Live IoT snapshot

---

## Project Structure

```
supply-chain-app/
├── app.py                    # Main Flask app — all routes and request handling
├── requirements.txt          # Python package dependencies
├── README.md                 # This file
│
├── modules/
│   ├── __init__.py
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
│   ├── upload.html           # CSV upload with live preview
│   ├── forecast.html         # Forecast results with data source banner
│   ├── optimization.html     # Pareto optimization results
│   ├── predict.html          # Smart Query — demand prediction + logistics optimizer
│   ├── rl_simulation.html    # RL agent training and decision output
│   ├── iot.html              # IoT sensor dashboard
│   └── dashboard.html        # Combined overview of all modules
│
└── static/
    └── css/
        └── style.css         # All application styles
```

---

## API Reference

In addition to the browser-facing pages, the app exposes a set of JSON endpoints for programmatic access:

| Method | Route | Description |
|---|---|---|
| `GET` | `/` | Home page |
| `GET / POST` | `/upload` | Dataset upload page |
| `GET / POST` | `/forecast` | Demand forecast results |
| `GET / POST` | `/optimization` | Pareto optimization results |
| `GET / POST` | `/predict` | Smart Query — demand and logistics |
| `GET / POST` | `/rl-simulation` | RL agent training and decision |
| `GET` | `/iot` | IoT sensor dashboard |
| `GET` | `/dashboard` | Combined full dashboard |
| `GET` | `/sample-csv` | Download a ready-to-use sample CSV |
| `POST` | `/sc/upload-ajax` | JSON: upload CSV, returns data preview stats |
| `POST` | `/sc/run-all` | JSON: run the full pipeline, returns summary |
| `POST` | `/sc/optimize` | JSON: optimize for a custom demand value |
| `POST` | `/sc/rl-decide` | JSON: get RL agent decision for a given state |
| `GET` | `/sc/iot-refresh` | JSON: fetch a fresh simulated IoT sensor snapshot |

---

## In-Memory Storage

All data is held in a single Python dictionary in server memory — nothing is ever written to disk:

```python
storage = {
    "dataset":         None,   # pandas DataFrame from your uploaded CSV
    "dataset_source":  None,   # "uploaded" or "synthetic"
    "dataset_stats":   None,   # Row count, date range, min/max/avg demand
    "forecast_result": None,   # Random Forest output
    "opt_result":      None,   # Pareto optimization output
    "rl_result":       None,   # RL agent simulation output
    "rl_qtable":       None,   # Trained Q-table (reused across page visits)
    "iot_history":     None,   # 24-hour simulated IoT history
    "iot_snapshot":    None,   # Most recent IoT sensor reading
}
```

**Key behaviours:**
- No setup required — zero configuration, zero files written to disk
- Uploading a new CSV replaces all stored data and clears cached model results
- Restarting the server wipes everything — you start completely fresh
- All browser tabs share the same in-memory state (single server process)
- Designed for local / single-user use; not intended for concurrent multi-user production

---

## Troubleshooting

**`ModuleNotFoundError` on startup**

Your virtual environment may not be activated. Run:
```bash
source venv/bin/activate   # macOS / Linux
venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

**Port 5000 is already in use**
```bash
PORT=8081 python app.py
```

**CSV upload shows a validation error**

Your CSV must have a `date` column (format `YYYY-MM-DD`) and a `demand` column (numeric values). Download the sample CSV from the Upload page and use it as a template.

**Forecast or prediction gives unexpected numbers**

The model trains from scratch on every visit to the Forecast page. Accuracy improves significantly with more historical data — at least 24 months is recommended for meaningful seasonal patterns.

**Charts do not appear**

Charts use Plotly loaded from a CDN. Make sure you have an internet connection. If you need offline support, download `plotly-2.27.0.min.js` and serve it from `static/js/`, then update the CDN link in `templates/base.html`.

---

## Notes

- All ML output is computed from your real uploaded data — nothing in the results is hardcoded
- The supplier and route pool (5 suppliers × 5 routes) is defined in `modules/optimization.py` and can be edited to reflect your actual suppliers
- IoT sensor data is randomly simulated on every request — it does not connect to real hardware
- The RL Q-table persists in memory across page visits within a single server session; restarting the server resets it
- The app is intentionally stateless across restarts — built for exploration, prototyping, and demos
