"""
Reinforcement Learning Module
Implements Q-Learning for adaptive supplier/route selection.
States: demand_level × traffic × supplier_availability
Actions: 25 combinations of 5 suppliers × 5 routes
"""

import numpy as np
import random
import json


# --- Environment Definition ---
DEMAND_LEVELS = ["very_low", "low", "medium", "high", "very_high"]
TRAFFIC_LEVELS = ["free", "light", "moderate", "heavy", "gridlock"]
AVAIL_LEVELS = ["scarce", "limited", "normal", "good", "excellent"]

NUM_STATES = len(DEMAND_LEVELS) * len(TRAFFIC_LEVELS) * len(AVAIL_LEVELS)  # 125
NUM_ACTIONS = 25  # 5 suppliers × 5 routes

# Cost matrix: action → (cost_factor, time_factor, emission_factor, reliability)
ACTION_PROPS = []
for s_rel in [0.75, 0.80, 0.88, 0.95, 0.98]:
    for t_factor in [0.6, 0.8, 1.0, 1.1, 1.4]:
        ACTION_PROPS.append((s_rel, t_factor))


def state_to_index(d_idx, t_idx, a_idx):
    return d_idx * 25 + t_idx * 5 + a_idx


def compute_reward(action, demand_level, traffic_level, avail_level):
    """
    Reward function:
    - Lower cost → higher reward
    - Faster delivery → higher reward
    - Higher reliability → higher reward
    - Penalize mismatch between demand and availability
    """
    s_rel, t_factor = ACTION_PROPS[action]
    base_cost = 50 + action * 3
    delivery_time = 5 * t_factor * (1 + traffic_level * 0.2)
    reliability_bonus = s_rel * 10

    cost_penalty = base_cost * (1 + demand_level * 0.1)
    avail_penalty = max(0, demand_level - avail_level) * 5

    reward = reliability_bonus - cost_penalty * 0.05 - delivery_time * 0.5 - avail_penalty
    return round(reward, 3)


def train_q_agent(episodes=300, alpha=0.1, gamma=0.9, epsilon_start=1.0, epsilon_end=0.05):
    """Train Q-Learning agent and return Q-table + reward history."""
    Q = np.zeros((NUM_STATES, NUM_ACTIONS))
    episode_rewards = []
    epsilon = epsilon_start
    decay = (epsilon_start - epsilon_end) / episodes

    for ep in range(episodes):
        # Random initial state
        d = random.randint(0, 4)
        t = random.randint(0, 4)
        a = random.randint(0, 4)
        state = state_to_index(d, t, a)
        total_reward = 0

        for step in range(20):
            if random.random() < epsilon:
                action = random.randint(0, NUM_ACTIONS - 1)
            else:
                action = int(np.argmax(Q[state]))

            reward = compute_reward(action, d, t, a)
            total_reward += reward

            # Transition: slightly random next state
            d_next = min(4, max(0, d + random.choice([-1, 0, 1])))
            t_next = min(4, max(0, t + random.choice([-1, 0, 1])))
            a_next = min(4, max(0, a + random.choice([-1, 0, 1])))
            next_state = state_to_index(d_next, t_next, a_next)

            # Q update
            Q[state, action] += alpha * (
                reward + gamma * np.max(Q[next_state]) - Q[state, action]
            )
            state = next_state
            d, t, a = d_next, t_next, a_next

        episode_rewards.append(round(total_reward, 3))
        epsilon = max(epsilon_end, epsilon - decay)

    return Q, episode_rewards


def get_best_action(Q, demand_level, traffic_level, avail_level):
    """Given current conditions, return the best action."""
    d_map = {"very_low": 0, "low": 1, "medium": 2, "high": 3, "very_high": 4}
    t_map = {"free": 0, "light": 1, "moderate": 2, "heavy": 3, "gridlock": 4}
    a_map = {"scarce": 0, "limited": 1, "normal": 2, "good": 3, "excellent": 4}

    d = d_map.get(demand_level, 2)
    t = t_map.get(traffic_level, 2)
    a = a_map.get(avail_level, 2)

    state = state_to_index(d, t, a)
    action = int(np.argmax(Q[state]))

    supplier_idx = action // 5
    route_idx = action % 5
    supplier_names = ["SupplierAlpha", "SupplierBeta", "SupplierGamma", "SupplierDelta", "SupplierEpsilon"]
    route_names = ["Route-Express", "Route-Highway", "Route-Direct", "Route-Balanced", "Route-EcoFriendly"]

    return {
        "action": action,
        "supplier": supplier_names[supplier_idx],
        "route": route_names[route_idx],
        "expected_reward": round(float(Q[state, action]), 3),
        "state": {"demand": demand_level, "traffic": traffic_level, "availability": avail_level}
    }


def run_rl_simulation(iot_data=None):
    """Train agent and produce results with IoT-aware state."""
    Q, rewards = train_q_agent(episodes=300)

    # Use IoT data if provided, otherwise defaults
    demand_level = "medium"
    traffic_level = "moderate"
    avail_level = "normal"

    if iot_data:
        traffic_map = {"low": "light", "medium": "moderate", "high": "heavy"}
        traffic_level = traffic_map.get(iot_data.get("traffic", "medium"), "moderate")

        load = iot_data.get("vehicle_load", 50)
        if load > 80:
            demand_level = "high"
        elif load > 60:
            demand_level = "medium"
        else:
            demand_level = "low"

        avail_level = "normal"

    best = get_best_action(Q, demand_level, traffic_level, avail_level)

    # Smooth rewards for display
    smoothed = []
    window = 10
    for i in range(len(rewards)):
        start = max(0, i - window)
        smoothed.append(round(np.mean(rewards[start:i+1]), 3))

    return {
        "episode_rewards": rewards,
        "smoothed_rewards": smoothed,
        "best_decision": best,
        "training_episodes": 300
    }
