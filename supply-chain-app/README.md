# Intelligent Demand Forecasting and Adaptive Optimization Framework
## Multi-Objective Supply Chain Selection

A complete college prototype demonstrating AI-powered supply chain management integrating Machine Learning, Multi-Objective Optimization, Reinforcement Learning, and IoT simulation.

---

## Project Overview

This system provides a full pipeline:

```
Upload Dataset → Forecast Demand → Optimize Routes → RL Adapts → Final Dashboard
```

### Modules

| Module | Technology | Purpose |
|--------|-----------|---------|
| Demand Forecasting | Random Forest | Predict future demand from historical data |
| Multi-Objective Optimization | Pareto / NSGA-II style | Select best supplier + route across 4 objectives |
| Reinforcement Learning | Q-Learning | Adaptively select supplier/route based on real-time state |
| IoT Simulation | Python random/numpy | Simulate real-time traffic, load, and temperature sensors |

---

## Features

- **CSV Upload** or auto-generated synthetic dataset
- **Random Forest** forecasting with MAPE & RMSE metrics
- **Pareto front** visualization for 25 supplier-route combinations
- **Q-Learning agent** with 125 states and 25 actions
- **IoT sensor simulation** with 24h history and live refresh
- **Integrated Dashboard** showing all results in one view
- **Plotly charts** (interactive) for all visualizations

---

## Tech Stack

- **Backend**: Python 3.11, Flask
- **ML**: scikit-learn (Random Forest)
- **Optimization**: Custom Pareto/NSGA-II implementation
- **RL**: Custom Q-Learning (numpy)
- **Visualization**: Plotly
- **Frontend**: HTML5, CSS3, Vanilla JS
- **Storage**: In-memory (Python dicts/lists — no database)

---

## File Structure

```
supply-chain-app/
├── app.py                    # Main Flask application
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── modules/
│   ├── forecasting.py        # Demand forecasting (Random Forest)
│   ├── optimization.py       # Multi-objective optimization (Pareto)
│   ├── rl_agent.py           # Q-Learning RL agent
│   └── iot_simulator.py      # IoT sensor simulation
├── templates/
│   ├── base.html             # Layout template
│   ├── index.html            # Home page
│   ├── upload.html           # Dataset upload
│   ├── forecast.html         # Forecast results
│   ├── optimization.html     # Optimization results
│   ├── rl_simulation.html    # RL agent results
│   ├── iot.html              # IoT simulation
│   └── dashboard.html        # Final integrated dashboard
├── static/
│   └── css/
│       └── style.css         # Application styles
└── utils/
    └── chart_helpers.py      # Plotly chart builders
```

---

## Setup Instructions (Windows)

### Prerequisites
- Python 3.10 or 3.11
- pip (comes with Python)

### Step-by-Step

1. **Clone or download** this project
2. **Open Command Prompt** in the `supply-chain-app/` folder
3. **Create a virtual environment** (optional but recommended):
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
4. **Install dependencies**:
   ```
   pip install -r requirements.txt
   ```
5. **Run the application**:
   ```
   python app.py
   ```
6. **Open browser** and go to `http://localhost:5000`

---

## How to Use

1. **Home** → Overview of all modules
2. **Upload** → Upload your CSV or use synthetic data
3. **Forecast** → View demand predictions and accuracy metrics
4. **Optimize** → See Pareto-optimal supplier+route combinations
5. **RL Agent** → View Q-Learning training and adaptive decisions
6. **IoT** → Real-time simulated sensor data (auto-refreshes)
7. **Dashboard** → All results integrated in one view

---

## Pages

| Route | Description |
|-------|------------|
| `/` | Home page |
| `/upload` | Upload dataset |
| `/forecast` | Demand forecast results |
| `/optimization` | Pareto optimization results |
| `/rl-simulation` | RL agent training and decision |
| `/iot` | IoT sensor simulation |
| `/dashboard` | Final integrated dashboard |
| `/api/iot-refresh` | API: get fresh IoT reading (JSON) |
| `/api/run-all` | API: trigger full pipeline (JSON) |

---

## Notes for College Submission

- No external database required — all data is stored in Python memory
- Synthetic dataset is auto-generated if no CSV is uploaded
- All ML/optimization is done with standard Python libraries
- IoT data refreshes every 10 seconds on the IoT page
- The RL agent trains 300 episodes on every page visit
