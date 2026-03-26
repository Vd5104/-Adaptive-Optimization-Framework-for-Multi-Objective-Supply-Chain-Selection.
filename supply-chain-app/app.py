"""
Main Flask Application
An Intelligent Demand Forecasting and Adaptive Optimization Framework
for Multi-Objective Supply Chain Selection.
"""

import os
import io
import json
import csv
import pandas as pd
from flask import Flask, render_template, request, jsonify, redirect, url_for, make_response

from modules.forecasting import run_forecast, generate_synthetic_dataset
from modules.optimization import run_optimization
from modules.rl_agent import run_rl_simulation, get_best_action, train_q_agent
from modules.iot_simulator import generate_iot_history, generate_iot_snapshot, get_iot_summary
from utils.chart_helpers import forecast_chart, pareto_chart, rl_reward_chart, iot_chart

app = Flask(__name__)
app.secret_key = "supply-chain-secret-key-2024"

# In-memory storage (no database)
storage = {
    "dataset": None,
    "forecast_result": None,
    "opt_result": None,
    "rl_result": None,
    "rl_qtable": None,
    "iot_history": None,
    "iot_snapshot": None,
}


# ── Home ──────────────────────────────────────────────────────────────────────

@app.route("/")
def home():
    return render_template("index.html")


# ── Upload & Sample CSV ────────────────────────────────────────────────────────

@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        if "file" in request.files and request.files["file"].filename:
            f = request.files["file"]
            try:
                df = pd.read_csv(f)
                if not {"date", "demand"}.issubset(df.columns):
                    return render_template("upload.html",
                        error="CSV must have at least 'date' and 'demand' columns.")
                storage["dataset"] = df
                # Clear cached results when new data is uploaded
                storage["forecast_result"] = None
                storage["opt_result"] = None
                storage["rl_result"] = None
                return redirect(url_for("forecast"))
            except Exception as e:
                return render_template("upload.html", error=f"Error reading file: {str(e)}")
        else:
            storage["dataset"] = generate_synthetic_dataset()
            storage["forecast_result"] = None
            storage["opt_result"] = None
            storage["rl_result"] = None
            return redirect(url_for("forecast"))
    return render_template("upload.html")


@app.route("/sample-csv")
def sample_csv():
    """Download a ready-to-use sample CSV file."""
    df = generate_synthetic_dataset()
    output = io.StringIO()
    df.to_csv(output, index=False)
    response = make_response(output.getvalue())
    response.headers["Content-Disposition"] = "attachment; filename=sample_demand_data.csv"
    response.headers["Content-Type"] = "text/csv"
    return response


# ── Forecast ──────────────────────────────────────────────────────────────────

@app.route("/forecast", methods=["GET", "POST"])
def forecast():
    if storage["dataset"] is None:
        storage["dataset"] = generate_synthetic_dataset()

    df = storage["dataset"]

    # Allow custom forecast via POST (interactive input)
    horizon = 12
    if request.method == "POST":
        try:
            horizon = int(request.form.get("horizon", 12))
            horizon = max(1, min(24, horizon))
        except ValueError:
            horizon = 12

    result = run_forecast(df, horizon=horizon)
    storage["forecast_result"] = result

    chart = forecast_chart(result)
    return render_template("forecast.html", result=result, chart_json=json.dumps(chart), horizon=horizon)


# ── Optimization ──────────────────────────────────────────────────────────────

@app.route("/optimization", methods=["GET", "POST"])
def optimization():
    demand = 150
    if storage["forecast_result"]:
        preds = storage["forecast_result"].get("future_predicted", [150])
        demand = int(preds[0]) if preds else 150

    # Allow user to override demand via POST
    if request.method == "POST":
        try:
            demand = int(request.form.get("demand", demand))
            demand = max(10, min(2000, demand))
        except ValueError:
            pass

    result = run_optimization(demand=demand)
    storage["opt_result"] = result

    chart = pareto_chart(result)
    return render_template("optimization.html",
        result=result,
        chart_json=json.dumps(chart),
        demand=demand)


# ── RL Simulation ─────────────────────────────────────────────────────────────

@app.route("/rl-simulation", methods=["GET", "POST"])
def rl_simulation():
    iot_snapshot = generate_iot_snapshot()
    storage["iot_snapshot"] = iot_snapshot

    # Allow user to set state manually
    demand_level = None
    traffic_level = None
    avail_level = None

    if request.method == "POST":
        demand_level = request.form.get("demand_level", None)
        traffic_level = request.form.get("traffic_level", None)
        avail_level = request.form.get("avail_level", None)
        # Override IoT snapshot with user input
        if traffic_level:
            iot_snapshot["traffic"] = {"light": "low", "moderate": "medium", "heavy": "high"}.get(traffic_level, "medium")

    result = run_rl_simulation(
        iot_data=iot_snapshot,
        demand_level=demand_level,
        traffic_level=traffic_level,
        avail_level=avail_level
    )
    storage["rl_result"] = result
    if "qtable" in result:
        storage["rl_qtable"] = result.pop("qtable")

    chart = rl_reward_chart(result)
    return render_template("rl_simulation.html",
        result=result,
        chart_json=json.dumps(chart),
        iot_snapshot=iot_snapshot,
        demand_level=demand_level or result["best_decision"]["state"]["demand"],
        traffic_level=traffic_level or result["best_decision"]["state"]["traffic"],
        avail_level=avail_level or result["best_decision"]["state"]["availability"])


# ── IoT ───────────────────────────────────────────────────────────────────────

@app.route("/iot")
def iot():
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


# ── Dashboard ─────────────────────────────────────────────────────────────────

@app.route("/dashboard")
def dashboard():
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

    summary = get_iot_summary(iot_h)

    return render_template("dashboard.html",
        forecast_result=fc,
        opt_result=opt,
        rl_result=rl,
        iot_snapshot=iot_snap,
        iot_summary=summary,
        forecast_chart=json.dumps(forecast_chart(fc)),
        pareto_chart_json=json.dumps(pareto_chart(opt)),
        rl_chart=json.dumps(rl_reward_chart(rl)),
        iot_chart_json=json.dumps(iot_chart(iot_h)))


# ── SC API routes (NOT under /api to avoid Express conflict) ──────────────────

@app.route("/sc/iot-refresh")
def sc_iot_refresh():
    """Return a fresh IoT snapshot as JSON."""
    snapshot = generate_iot_snapshot()
    storage["iot_snapshot"] = snapshot
    return jsonify(snapshot)


@app.route("/sc/run-all", methods=["POST"])
def sc_run_all():
    """Re-run the full pipeline and return JSON summary."""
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
        "next_month_demand": fc["future_predicted"][0] if fc["future_predicted"] else None,
        "best_supplier": opt["best_solution"]["supplier_name"],
        "best_route": opt["best_solution"]["route_name"],
        "best_cost": opt["best_solution"]["cost"],
        "best_delivery_time": opt["best_solution"]["delivery_time"],
        "service_level": opt["best_solution"]["service_level"],
        "rl_supplier": rl["best_decision"]["supplier"],
        "rl_route": rl["best_decision"]["route"],
        "rl_reward": rl["best_decision"]["expected_reward"],
        "pareto_count": opt["num_pareto"],
        "iot": snap
    })


@app.route("/sc/optimize", methods=["POST"])
def sc_optimize():
    """Run optimization with a custom demand value and return JSON."""
    data = request.get_json(silent=True) or {}
    try:
        demand = int(data.get("demand", 150))
        demand = max(10, min(2000, demand))
    except (ValueError, TypeError):
        demand = 150

    result = run_optimization(demand=demand)
    storage["opt_result"] = result
    best = result["best_solution"]
    return jsonify({
        "status": "ok",
        "demand": demand,
        "best_supplier": best["supplier_name"],
        "best_route": best["route_name"],
        "cost": best["cost"],
        "delivery_time": best["delivery_time"],
        "carbon_emissions": best["carbon_emissions"],
        "service_level": best["service_level"],
        "pareto_count": result["num_pareto"]
    })


@app.route("/sc/rl-decide", methods=["POST"])
def sc_rl_decide():
    """Return RL agent decision for given state."""
    data = request.get_json(silent=True) or {}
    demand_level = data.get("demand_level", "medium")
    traffic_level = data.get("traffic_level", "moderate")
    avail_level = data.get("avail_level", "normal")

    # Use cached Q-table if available, otherwise train fresh
    if storage["rl_qtable"] is not None:
        Q = storage["rl_qtable"]
    else:
        Q, _ = train_q_agent(episodes=300)
        storage["rl_qtable"] = Q

    decision = get_best_action(Q, demand_level, traffic_level, avail_level)
    return jsonify({"status": "ok", "decision": decision})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
