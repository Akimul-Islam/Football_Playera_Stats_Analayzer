# ml_model.py - Beginner-friendly KNN algorithm to find the K nearest performers around a chosen player

import numpy as np
from models import MIN_MINUTES

# Per-90 minute stats used as features for KNN Euclidean distance
ML_FEATURES = [
    "goals_per90",
    "assists_per90",
    "shots_per90",
    "passes_per90",
    "tackles_per90",
    "interceptions_per90",
    "clearances_per90",
    "clean_sheets_per90",
    "saves_per90",
]


# Standardize features using Z-score: (value - mean) / std
def standardize_features(X):
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    # Replace 0 with 1 so we never divide by zero
    std = np.where(std == 0, 1.0, std)
    return (X - mean) / std


# Build a clean player dictionary from a DataFrame row
def _row_to_player_dict(row):
    data = {
        "player_id": row["player_id"],
        "name": row["name"],
        "team": row["team"],
        "position": row["position"],
        "appearances": int(row["appearances"]),
        "minutes": int(row["minutes"]),
    }
    for feat in ML_FEATURES:
        data[feat] = float(row[feat])
    return data


# Find the K nearest performers around a chosen player using KNN Euclidean distance
def find_k_nearest_performers(df, player_name, k=5, min_minutes=MIN_MINUTES):
    if df.empty:
        return {"error": "No player data available for this season."}

    # Keep players with enough minutes so per-90 rates are meaningful
    eligible = df[df["minutes"] >= min_minutes].reset_index(drop=True)
    if len(eligible) < 2:
        return {
            "error": (
                "Not enough players with recorded minutes in this season yet.\n"
                "Add match day stats for at least 2 players in the Match Day tab first."
            )
        }

    matches = eligible.index[eligible["name"] == player_name].tolist()
    if not matches:
        return {"error": f"Player '{player_name}' does not have enough minutes in this season."}

    target_idx = matches[0]

    # Step 1: Extract and standardize all per-90 stat features
    X_raw = eligible[ML_FEATURES].to_numpy(dtype=float)
    X_scaled = standardize_features(X_raw)

    # Step 2: Calculate Euclidean distance from the selected player to every other player
    target_vec = X_scaled[target_idx]
    distances = np.sqrt(np.sum((X_scaled - target_vec) ** 2, axis=1))

    # Step 3: Sort by smallest distance and pick the K nearest performers (skipping the player themselves)
    sorted_indices = np.argsort(distances)
    neighbors = []
    for idx in sorted_indices:
        if idx == target_idx:
            continue
        dist = float(distances[idx])
        similarity = round(100.0 / (1.0 + dist), 1)
        neighbor_info = _row_to_player_dict(eligible.iloc[idx])
        neighbor_info["rank"] = len(neighbors) + 1
        neighbor_info["distance"] = round(dist, 2)
        neighbor_info["similarity"] = similarity
        neighbors.append(neighbor_info)
        if len(neighbors) >= k:
            break

    # Step 4: Calculate the average per-90 stats of the K nearest neighbors (for chart comparison)
    avg_neighbor_stats = {}
    for feat in ML_FEATURES:
        vals = [n[feat] for n in neighbors]
        avg_neighbor_stats[feat] = round(float(np.mean(vals)), 2) if vals else 0.0

    return {
        "error": None,
        "target": _row_to_player_dict(eligible.iloc[target_idx]),
        "neighbors": neighbors,
        "avg_neighbor_stats": avg_neighbor_stats,
        "eligible_df": eligible,
    }
