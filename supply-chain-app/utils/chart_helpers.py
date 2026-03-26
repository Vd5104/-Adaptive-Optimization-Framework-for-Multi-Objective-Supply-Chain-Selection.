"""
Chart helpers using Plotly to generate JSON-serializable chart data.
"""

import plotly.graph_objects as go
import plotly.utils
import json


def forecast_chart(forecast_result):
    """Build a Plotly chart dict for demand forecast."""
    fig = go.Figure()

    # Training data
    fig.add_trace(go.Scatter(
        x=forecast_result["train_dates"],
        y=forecast_result["train_actual"],
        name="Training Actual",
        mode="lines",
        line=dict(color="#4f86c6", width=2)
    ))

    # Test actual
    fig.add_trace(go.Scatter(
        x=forecast_result["test_dates"],
        y=forecast_result["test_actual"],
        name="Test Actual",
        mode="lines+markers",
        line=dict(color="#2ecc71", width=2)
    ))

    # Test predicted
    fig.add_trace(go.Scatter(
        x=forecast_result["test_dates"],
        y=forecast_result["test_predicted"],
        name="Predicted",
        mode="lines+markers",
        line=dict(color="#e74c3c", width=2, dash="dash")
    ))

    # Future forecast
    fig.add_trace(go.Scatter(
        x=forecast_result["future_dates"],
        y=forecast_result["future_predicted"],
        name="Future Forecast",
        mode="lines+markers",
        line=dict(color="#f39c12", width=2, dash="dot")
    ))

    fig.update_layout(
        title="Demand Forecast",
        xaxis_title="Date",
        yaxis_title="Demand",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return json.loads(plotly.utils.PlotlyJSONEncoder().encode(fig))


def pareto_chart(opt_result):
    """Build a Plotly scatter for Pareto front."""
    pareto = opt_result["pareto_solutions"]
    all_sol = opt_result["all_solutions"]
    best = opt_result["best_solution"]

    fig = go.Figure()

    # All solutions (background)
    fig.add_trace(go.Scatter(
        x=[s["cost"] for s in all_sol],
        y=[s["delivery_time"] for s in all_sol],
        mode="markers",
        name="All Solutions",
        marker=dict(color="#bdc3c7", size=6),
        text=[f"{s['supplier_name']} + {s['route_name']}" for s in all_sol],
        hovertemplate="<b>%{text}</b><br>Cost: %{x}<br>Time: %{y}<extra></extra>"
    ))

    # Pareto front
    fig.add_trace(go.Scatter(
        x=[s["cost"] for s in pareto],
        y=[s["delivery_time"] for s in pareto],
        mode="markers+text",
        name="Pareto Optimal",
        marker=dict(color="#e74c3c", size=10, symbol="diamond"),
        text=[f"{s['supplier_id']}+{s['route_id']}" for s in pareto],
        textposition="top center",
        hovertemplate="<b>%{text}</b><br>Cost: %{x}<br>Time: %{y}<extra></extra>"
    ))

    # Best solution
    fig.add_trace(go.Scatter(
        x=[best["cost"]],
        y=[best["delivery_time"]],
        mode="markers",
        name="Best Solution",
        marker=dict(color="#2ecc71", size=15, symbol="star"),
        hovertemplate=f"<b>Best: {best['supplier_name']} + {best['route_name']}</b><br>Cost: {best['cost']}<br>Time: {best['delivery_time']}<extra></extra>"
    ))

    fig.update_layout(
        title="Pareto Front: Cost vs Delivery Time",
        xaxis_title="Cost",
        yaxis_title="Delivery Time (days)",
        template="plotly_white"
    )
    return json.loads(plotly.utils.PlotlyJSONEncoder().encode(fig))


def rl_reward_chart(rl_result):
    """Build a Plotly line chart for RL reward trend."""
    episodes = list(range(1, len(rl_result["smoothed_rewards"]) + 1))

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=episodes,
        y=rl_result["episode_rewards"],
        name="Episode Reward",
        mode="lines",
        line=dict(color="#bdc3c7", width=1),
        opacity=0.5
    ))

    fig.add_trace(go.Scatter(
        x=episodes,
        y=rl_result["smoothed_rewards"],
        name="Smoothed Reward",
        mode="lines",
        line=dict(color="#9b59b6", width=2.5)
    ))

    fig.update_layout(
        title="Q-Learning: Reward Over Training Episodes",
        xaxis_title="Episode",
        yaxis_title="Total Reward",
        template="plotly_white"
    )
    return json.loads(plotly.utils.PlotlyJSONEncoder().encode(fig))


def iot_chart(iot_history):
    """Build an IoT trend chart for load and traffic."""
    timestamps = [r["timestamp"] for r in iot_history]
    loads = [r["vehicle_load"] for r in iot_history]
    temps = [r["temperature"] for r in iot_history]
    traffic_indices = [r["traffic_index"] for r in iot_history]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=timestamps, y=loads,
        name="Vehicle Load (%)",
        mode="lines+markers",
        line=dict(color="#e67e22", width=2),
        yaxis="y1"
    ))

    fig.add_trace(go.Scatter(
        x=timestamps, y=traffic_indices,
        name="Traffic Index (1-3)",
        mode="lines+markers",
        line=dict(color="#c0392b", width=2),
        yaxis="y2"
    ))

    fig.update_layout(
        title="IoT Sensor Data (Last 24 Hours)",
        xaxis_title="Timestamp",
        yaxis=dict(title=dict(text="Vehicle Load (%)", font=dict(color="#e67e22"))),
        yaxis2=dict(title=dict(text="Traffic Index", font=dict(color="#c0392b")), overlaying="y", side="right"),
        template="plotly_white",
        legend=dict(orientation="h", y=1.1)
    )
    return json.loads(plotly.utils.PlotlyJSONEncoder().encode(fig))
