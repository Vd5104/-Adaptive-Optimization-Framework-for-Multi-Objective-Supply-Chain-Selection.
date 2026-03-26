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

from modules.forecasting import run_forecast, generate_synthetic_dataset, predict_single_point, get_model_trained
from modules.optimization import run_optimization
from modules.rl_agent import run_rl_simulation, get_best_action, train_q_agent
from modules.iot_simulator import generate_iot_history, generate_iot_snapshot, get_iot_summary
from utils.chart_helpers import forecast_chart, pareto_chart, rl_reward_chart, iot_chart

app = Flask(__name__)
app.secret_key = "supply-chain-secret-key-2024"

# In-memory storage (no database)
storage = {
    "dataset": None,
    "dataset_source": None,
    "dataset_stats": None,
    "forecast_result": None,
    "opt_result": None,
    "rl_result": None,
    "rl_qtable": None,
    "iot_history": None,
    "iot_snapshot": None,
}


def compute_dataset_stats(df):
    """Compute summary statistics for the uploaded dataset."""
    stats = {
        "rows": len(df),
        "columns": list(df.columns),
        "date_min": str(df["date"].min()) if "date" in df.columns else "N/A",
        "date_max": str(df["date"].max()) if "date" in df.columns else "N/A",
        "demand_min": round(float(df["demand"].min()), 2) if "demand" in df.columns else 0,
        "demand_max": round(float(df["demand"].max()), 2) if "demand" in df.columns else 0,
        "demand_mean": round(float(df["demand"].mean()), 2) if "demand" in df.columns else 0,
        "demand_std": round(float(df["demand"].std()), 2) if "demand" in df.columns else 0,
        "has_region": "region" in df.columns,
        "has_cost": "cost" in df.columns,
        "has_delivery": "delivery_time" in df.columns,
        "sample_rows": df.head(5).to_dict(orient="records"),
    }
    return stats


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
                storage["dataset_source"] = "uploaded"
                storage["dataset_stats"] = compute_dataset_stats(df)
                storage["forecast_result"] = None
                storage["opt_result"] = None
                storage["rl_result"] = None
                return redirect(url_for("forecast"))
            except Exception as e:
                return render_template("upload.html", error=f"Error reading file: {str(e)}")
        else:
            df = generate_synthetic_dataset()
            storage["dataset"] = df
            storage["dataset_source"] = "synthetic"
            storage["dataset_stats"] = compute_dataset_stats(df)
            storage["forecast_result"] = None
            storage["opt_result"] = None
            storage["rl_result"] = None
            return redirect(url_for("forecast"))
    return render_template("upload.html")


@app.route("/sc/upload-ajax", methods=["POST"])
def sc_upload_ajax():
    """AJAX endpoint: upload CSV, validate, store, return preview stats as JSON."""
    use_synthetic = request.form.get("use_synthetic") == "1"

    if use_synthetic:
        df = generate_synthetic_dataset()
        source = "synthetic"
    elif "file" in request.files and request.files["file"].filename:
        f = request.files["file"]
        try:
            df = pd.read_csv(f)
        except Exception as e:
            return jsonify({"ok": False, "error": f"Could not parse CSV: {str(e)}"}), 400
        if not {"date", "demand"}.issubset(df.columns):
            return jsonify({"ok": False, "error": "CSV must have 'date' and 'demand' columns."}), 400
        source = "uploaded"
    else:
        return jsonify({"ok": False, "error": "No file provided."}), 400

    storage["dataset"] = df
    storage["dataset_source"] = source
    storage["dataset_stats"] = compute_dataset_stats(df)
    storage["forecast_result"] = None
    storage["opt_result"] = None
    storage["rl_result"] = None

    return jsonify({"ok": True, "source": source, "stats": storage["dataset_stats"]})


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
        df = generate_synthetic_dataset()
        storage["dataset"] = df
        storage["dataset_source"] = "synthetic"
        storage["dataset_stats"] = compute_dataset_stats(df)

    df = storage["dataset"]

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
    return render_template(
        "forecast.html",
        result=result,
        chart_json=json.dumps(chart),
        horizon=horizon,
        dataset_source=storage.get("dataset_source", "unknown"),
        dataset_stats=storage.get("dataset_stats"),
    )


# ── Optimization ──────────────────────────────────────────────────────────────

@app.route("/optimization", methods=["GET", "POST"])
def optimization():
    demand = 150
    if storage["forecast_result"]:
        preds = storage["forecast_result"].get("future_predicted", [150])
        demand = int(preds[0]) if preds else 150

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

    demand_level = None
    traffic_level = None
    avail_level = None

    if request.method == "POST":
        demand_level = request.form.get("demand_level", None)
        traffic_level = request.form.get("traffic_level", None)
        avail_level = request.form.get("avail_level", None)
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


# ── Smart Query / Custom Prediction ──────────────────────────────────────────

@app.route("/predict", methods=["GET", "POST"])
def predict():
    """
    New feature: give custom inputs, get AI-powered output.
    Two modes:
      1. Demand Forecast: enter month + year → predicted demand
      2. Logistics Optimizer: enter demand amount → best supplier/route
    """
    mode = request.form.get("mode", "demand") if request.method == "POST" else request.args.get("mode", "demand")

    demand_result = None
    logistics_result = None
    model_ready = get_model_trained()

    if request.method == "POST":
        if mode == "demand":
            month = request.form.get("month", "")
            year = request.form.get("year", "")
            if month and year:
                try:
                    month = int(month)
                    year = int(year)
                    if not model_ready:
                        if storage["dataset"] is None:
                            df = generate_synthetic_dataset()
                            storage["dataset"] = df
                            storage["dataset_source"] = "synthetic"
                            storage["dataset_stats"] = compute_dataset_stats(df)
                        run_forecast(storage["dataset"])
                        model_ready = True

                    pred = predict_single_point(month, year)
                    if pred is not None:
                        import calendar
                        month_name = calendar.month_name[month]
                        demand_result = {
                            "month": month,
                            "year": year,
                            "month_name": month_name,
                            "predicted_demand": pred,
                            "confidence": "High" if model_ready else "Low",
                        }
                except (ValueError, TypeError) as e:
                    demand_result = {"error": str(e)}

        elif mode == "logistics":
            try:
                demand_val = int(request.form.get("demand_val", 150))
                demand_val = max(10, min(5000, demand_val))
                opt = run_optimization(demand=demand_val)
                best = opt["best_solution"]
                pareto = opt["pareto_solutions"]
                logistics_result = {
                    "demand": demand_val,
                    "best_supplier": best["supplier_name"],
                    "best_route": best["route_name"],
                    "cost": best["cost"],
                    "delivery_time": best["delivery_time"],
                    "carbon_emissions": best["carbon_emissions"],
                    "service_level": best["service_level"],
                    "pareto_count": opt["num_pareto"],
                    "all_pareto": pareto,
                }
            except (ValueError, TypeError) as e:
                logistics_result = {"error": str(e)}

    import datetime
    current_year = datetime.datetime.now().year
    months = [
        (1, "January"), (2, "February"), (3, "March"), (4, "April"),
        (5, "May"), (6, "June"), (7, "July"), (8, "August"),
        (9, "September"), (10, "October"), (11, "November"), (12, "December"),
    ]

    return render_template(
        "predict.html",
        mode=mode,
        model_ready=model_ready,
        demand_result=demand_result,
        logistics_result=logistics_result,
        current_year=current_year,
        months=months,
    )


# ── Dashboard ─────────────────────────────────────────────────────────────────

@app.route("/dashboard")
def dashboard():
    if storage["dataset"] is None:
        df = generate_synthetic_dataset()
        storage["dataset"] = df
        storage["dataset_source"] = "synthetic"
        storage["dataset_stats"] = compute_dataset_stats(df)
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


# ── SC API routes ─────────────────────────────────────────────────────────────

@app.route("/sc/iot-refresh")
def sc_iot_refresh():
    snapshot = generate_iot_snapshot()
    storage["iot_snapshot"] = snapshot
    return jsonify(snapshot)


@app.route("/sc/run-all", methods=["POST"])
def sc_run_all():
    if storage["dataset"] is None:
        df = generate_synthetic_dataset()
        storage["dataset"] = df
        storage["dataset_source"] = "synthetic"
        storage["dataset_stats"] = compute_dataset_stats(df)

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
    data = request.get_json(silent=True) or {}
    demand_level = data.get("demand_level", "medium")
    traffic_level = data.get("traffic_level", "moderate")
    avail_level = data.get("avail_level", "normal")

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
