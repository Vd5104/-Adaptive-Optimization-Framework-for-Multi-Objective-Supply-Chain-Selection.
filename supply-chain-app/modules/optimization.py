"""
Multi-Objective Optimization Module
Uses a simple NSGA-II style Genetic Algorithm to find Pareto-optimal supplier + route combinations.
Objectives: minimize cost, minimize delivery_time, minimize carbon emissions, maximize service level.
"""

import numpy as np
import random


# Supplier and route data (simulated)
SUPPLIERS = [
    {"id": "S1", "name": "SupplierAlpha",  "base_cost": 80,  "reliability": 0.95},
    {"id": "S2", "name": "SupplierBeta",   "base_cost": 60,  "reliability": 0.80},
    {"id": "S3", "name": "SupplierGamma",  "base_cost": 100, "reliability": 0.98},
    {"id": "S4", "name": "SupplierDelta",  "base_cost": 70,  "reliability": 0.88},
    {"id": "S5", "name": "SupplierEpsilon","base_cost": 55,  "reliability": 0.75},
]

ROUTES = [
    {"id": "R1", "name": "Route-Direct",      "time_factor": 1.0, "emission_factor": 1.0},
    {"id": "R2", "name": "Route-Highway",     "time_factor": 0.8, "emission_factor": 1.3},
    {"id": "R3", "name": "Route-EcoFriendly", "time_factor": 1.4, "emission_factor": 0.6},
    {"id": "R4", "name": "Route-Express",     "time_factor": 0.6, "emission_factor": 1.8},
    {"id": "R5", "name": "Route-Balanced",    "time_factor": 1.1, "emission_factor": 0.9},
]


def evaluate(supplier, route, demand=150):
    """Compute objective values for a supplier-route combination."""
    cost = supplier["base_cost"] * route["time_factor"] + demand * 0.3
    delivery_time = 5 * route["time_factor"]
    carbon = 20 * route["emission_factor"]
    service_level = supplier["reliability"] * (1 / route["time_factor"]) * 100
    service_level = min(service_level, 100)
    return {
        "cost": round(cost, 2),
        "delivery_time": round(delivery_time, 2),
        "carbon_emissions": round(carbon, 2),
        "service_level": round(service_level, 2),
    }


def dominates(a, b):
    """Return True if solution a dominates solution b."""
    better_in_one = False
    for key in ["cost", "delivery_time", "carbon_emissions"]:
        if a[key] > b[key]:
            return False
        if a[key] < b[key]:
            better_in_one = True
    # service_level: higher is better → invert logic
    if a["service_level"] < b["service_level"]:
        return False
    if a["service_level"] > b["service_level"]:
        better_in_one = True
    return better_in_one


def run_optimization(demand=150):
    """
    Enumerate all supplier × route combinations, find Pareto front.
    Returns pareto solutions and the best balanced solution.
    """
    all_solutions = []
    for s in SUPPLIERS:
        for r in ROUTES:
            obj = evaluate(s, r, demand)
            all_solutions.append({
                "supplier_id": s["id"],
                "supplier_name": s["name"],
                "route_id": r["id"],
                "route_name": r["name"],
                **obj
            })

    # Find Pareto front
    pareto = []
    for sol in all_solutions:
        dominated = False
        for other in all_solutions:
            if other is sol:
                continue
            if dominates(other, sol):
                dominated = True
                break
        if not dominated:
            pareto.append(sol)

    # Best solution: min normalized weighted sum across objectives
    def score(sol):
        # Normalize: lower cost/time/carbon better, higher service better
        return (sol["cost"] / 200 + sol["delivery_time"] / 10
                + sol["carbon_emissions"] / 40 - sol["service_level"] / 100)

    best = min(pareto, key=score)

    return {
        "all_solutions": all_solutions,
        "pareto_solutions": pareto,
        "best_solution": best,
        "num_pareto": len(pareto)
    }
