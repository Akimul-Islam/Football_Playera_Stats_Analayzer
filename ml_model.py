# ml_model.py - Beginner-friendly KNN Nearest Performers, K-Tuning Curve, and Confusion Matrix

import numpy as np
from models import POSITIONS, MIN_MINUTES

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
def standardize_features(X, mean=None, std=None):
    if mean is None:
        mean = np.mean(X, axis=0)
    if std is None:
        std = np.std(X, axis=0)
        # Replace 0 with 1 so we never divide by zero
        std = np.where(std == 0, 1.0, std)
    return (X - mean) / std, mean, std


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
    X_scaled, _, _ = standardize_features(X_raw)

    # Step 2: Calculate Euclidean distance from the selected player to every other player
    target_vec = X_scaled[target_idx]
    distances = np.sqrt(np.sum((X_scaled - target_vec) ** 2, axis=1))

    # Step 3: Pick the K closest performers (excluding the player themselves)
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

    return {
        "error": None,
        "target": _row_to_player_dict(eligible.iloc[target_idx]),
        "neighbors": neighbors,
        "eligible_df": eligible,
    }


# Split the DataFrame 80% train / 20% test while keeping every position balanced
def train_test_split_stratified(df, test_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    train_indices = []
    test_indices = []

    for pos in POSITIONS:
        pos_idx = df.index[df["position"] == pos].to_numpy(copy=True)
        if len(pos_idx) == 0:
            continue
        rng.shuffle(pos_idx)
        n_test = max(1, int(len(pos_idx) * test_ratio)) if len(pos_idx) >= 2 else 0
        test_indices.extend(pos_idx[:n_test])
        train_indices.extend(pos_idx[n_test:])

    return df.loc[train_indices].copy(), df.loc[test_indices].copy()


# Predict one test player's position from the K closest training players
def knn_predict_one(X_train, y_train, test_point, k=5):
    distances = np.sqrt(np.sum((X_train - test_point) ** 2, axis=1))
    nearest_indices = np.argsort(distances)[:k]

    votes = {}
    for idx in nearest_indices:
        label = y_train[idx]
        votes[label] = votes.get(label, 0) + 1

    return max(votes, key=votes.get)


# Build a 4x4 Confusion Matrix (rows = Actual position, columns = Predicted position)
def build_confusion_matrix(y_true, y_pred, labels=POSITIONS):
    label_to_idx = {label: i for i, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)

    for actual, predicted in zip(y_true, y_pred):
        if actual in label_to_idx and predicted in label_to_idx:
            matrix[label_to_idx[actual], label_to_idx[predicted]] += 1

    return matrix


# Evaluate KNN classification accuracy and return the 4x4 Confusion Matrix
def evaluate_knn_classifier(df, k=5, min_minutes=MIN_MINUTES):
    if df.empty:
        return {"error": "No player data available for this season."}

    eligible = df[df["minutes"] >= min_minutes].reset_index(drop=True)
    if len(eligible) < 10:
        return {
            "error": (
                "Need at least 10 players with recorded minutes in this season\n"
                "to evaluate KNN accuracy and build the Confusion Matrix."
            ),
            "matrix": np.zeros((len(POSITIONS), len(POSITIONS)), dtype=int),
            "accuracy": 0.0,
            "train_count": 0,
            "test_count": 0,
        }

    train_df, test_df = train_test_split_stratified(eligible, test_ratio=0.2, seed=42)

    X_train_raw = train_df[ML_FEATURES].to_numpy(dtype=float)
    y_train = train_df["position"].to_numpy()
    X_test_raw = test_df[ML_FEATURES].to_numpy(dtype=float)
    y_test = test_df["position"].to_numpy()

    # Fit mean/std only on training data to avoid data leakage
    X_train, mean, std = standardize_features(X_train_raw)
    X_test, _, _ = standardize_features(X_test_raw, mean, std)

    k_safe = min(k, len(X_train))
    y_pred = [knn_predict_one(X_train, y_train, point, k=k_safe) for point in X_test]

    matrix = build_confusion_matrix(y_test, y_pred, POSITIONS)
    correct = int(np.trace(matrix))
    total = len(y_test)
    accuracy = round((correct / total) * 100.0, 1) if total > 0 else 0.0

    return {
        "error": None,
        "matrix": matrix,
        "accuracy": accuracy,
        "train_count": len(train_df),
        "test_count": len(test_df),
    }


# Evaluate KNN accuracy across multiple values of k for the Line Chart
def evaluate_knn_over_k(df, k_values=(1, 3, 5, 7, 9, 11, 13), min_minutes=MIN_MINUTES):
    k_list = []
    acc_list = []
    for k in k_values:
        res = evaluate_knn_classifier(df, k=k, min_minutes=min_minutes)
        if res.get("error") is None:
            k_list.append(k)
            acc_list.append(res["accuracy"])
    return k_list, acc_list
