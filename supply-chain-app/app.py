"""
Main Flask Application
An Intelligent Demand Forecasting and Adaptive Optimization Framework
for Multi-Objective Supply Chain Selection.
"""

import os
import json
import io
import pandas as pd
from flask import Flask, render_template, request, jsonify, redirect, url_for, session

from modules.forecasting import run_forecast, generate_synthetic_dataset
from modules.optimization import run_optimization
from modules.rl_agent import run_rl_simulation
from modules.iot_simulator import generate_iot_history, generate_iot_snapshot, get_iot_summary
from utils.chart_helpers import forecast_chart, pareto_chart, rl_reward_chart, iot_chart

app = Flask(__name__)
app.secret_key = "supply-chain-secret-key-2024"

# In-memory storage (no database)
storage = {
    "dataset": None,          # Loaded pandas DataFrame
    "forecast_result": None,  # Output of forecasting module
    "opt_result": None,       # Output of optimization module
    "rl_result": None,        # Output of RL module
    "iot_history": None,      # IoT simulation history
    "iot_snapshot": None,     # Latest IoT reading
}


@app.route("/")
def home():
    """Home page with project overview."""
    return render_template("index.html")


@app.route("/upload", methods=["GET", "POST"])
def upload():
    """Upload dataset page."""
    if request.method == "POST":
        if "file" in request.files and request.files["file"].filename:
            f = request.files["file"]
            try:
                df = pd.read_csv(f)
                required_cols = {"date", "demand"}
                if not required_cols.issubset(df.columns):
                    return render_template("upload.html",
                        error="CSV must have at least 'date' and 'demand' columns.")
                storage["dataset"] = df
                return redirect(url_for("forecast"))
            except Exception as e:
                return render_template("upload.html", error=f"Error reading file: {str(e)}")
        else:
            # Use synthetic dataset
            storage["dataset"] = generate_synthetic_dataset()
            return redirect(url_for("forecast"))

    return render_template("upload.html")


@app.route("/forecast")
def forecast():
    """Run demand forecasting and display results."""
    if storage["dataset"] is None:
        storage["dataset"] = generate_synthetic_dataset()

    df = storage["dataset"]
    result = run_forecast(df)
    storage["forecast_result"] = result

    chart = forecast_chart(result)
    return render_template("forecast.html", result=result, chart_json=json.dumps(chart))


@app.route("/optimization")
def optimization():
    """Run multi-objective optimization and display results."""
    demand = 150  # Default demand
    if storage["forecast_result"]:
        future_preds = storage["forecast_result"].get("future_predicted", [150])
        demand = int(future_preds[0]) if future_preds else 150

    result = run_optimization(demand=demand)
    storage["opt_result"] = result

    chart = pareto_chart(result)
    return render_template("optimization.html",
        result=result,
        chart_json=json.dumps(chart),
        demand=demand)


@app.route("/rl-simulation")
def rl_simulation():
    """Run RL simulation and display results."""
    iot_snapshot = generate_iot_snapshot()
    storage["iot_snapshot"] = iot_snapshot

    result = run_rl_simulation(iot_data=iot_snapshot)
    storage["rl_result"] = result

    chart = rl_reward_chart(result)
    return render_template("rl_simulation.html",
        result=result,
        chart_json=json.dumps(chart),
        iot_snapshot=iot_snapshot)


@app.route("/iot")
def iot():
    """IoT simulation layer page."""
    history = generate_iot_history(n=24)
    storage["iot_history"] = history
    snapshot = generate_iot_snapshot()
    storage["iot_snapshot"] = snapshot
    summary = get_iot_summary(history)
    chart = iot_chart(history)
    return render_template("iot.html",
        history=history,
        snapshot=snapshot,
        summary=summary,
        chart_json=json.dumps(chart))


@app.route("/dashboard")
def dashboard():
    """Final integrated dashboard showing all results."""
    # Ensure all modules have run
    if storage["dataset"] is None:
        storage["dataset"] = generate_synthetic_dataset()
    if storage["forecast_result"] is None:
        storage["forecast_result"] = run_forecast(storage["dataset"])
    if storage["opt_result"] is None:
        demand = int(storage["forecast_result"]["future_predicted"][0])
        storage["opt_result"] = run_optimization(demand=demand)
    if storage["iot_history"] is None:
        storage["iot_history"] = generate_iot_history(n=24)
    if storage["iot_snapshot"] is None:
        storage["iot_snapshot"] = generate_iot_snapshot()
    if storage["rl_result"] is None:
        storage["rl_result"] = run_rl_simulation(iot_data=storage["iot_snapshot"])

    fc = storage["forecast_result"]
    opt = storage["opt_result"]
    rl = storage["rl_result"]
    iot_h = storage["iot_history"]
    iot_snap = storage["iot_snapshot"]

    f_chart = forecast_chart(fc)
    p_chart = pareto_chart(opt)
    r_chart = rl_reward_chart(rl)
    i_chart = iot_chart(iot_h)

    summary = get_iot_summary(iot_h)

    return render_template("dashboard.html",
        forecast_result=fc,
        opt_result=opt,
        rl_result=rl,
        iot_snapshot=iot_snap,
        iot_summary=summary,
        forecast_chart=json.dumps(f_chart),
        pareto_chart_json=json.dumps(p_chart),
        rl_chart=json.dumps(r_chart),
        iot_chart_json=json.dumps(i_chart))


@app.route("/api/iot-refresh")
def api_iot_refresh():
    """API endpoint to get fresh IoT snapshot (for dynamic updates)."""
    snapshot = generate_iot_snapshot()
    storage["iot_snapshot"] = snapshot
    return jsonify(snapshot)


@app.route("/api/run-all")
def api_run_all():
    """Trigger full pipeline and return JSON summary."""
    if storage["dataset"] is None:
        storage["dataset"] = generate_synthetic_dataset()
    fc = run_forecast(storage["dataset"])
    storage["forecast_result"] = fc

    demand = int(fc["future_predicted"][0]) if fc["future_predicted"] else 150
    opt = run_optimization(demand=demand)
    storage["opt_result"] = opt

    snap = generate_iot_snapshot()
    storage["iot_snapshot"] = snap

    rl = run_rl_simulation(iot_data=snap)
    storage["rl_result"] = rl

    return jsonify({
        "status": "ok",
        "metrics": fc["metrics"],
        "best_supplier": opt["best_solution"]["supplier_name"],
        "best_route": opt["best_solution"]["route_name"],
        "rl_decision": rl["best_decision"],
        "pareto_count": opt["num_pareto"]
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
