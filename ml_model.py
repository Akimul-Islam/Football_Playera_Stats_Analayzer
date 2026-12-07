import numpy as np

DEFAULT_K = 3
DEFAULT_MIN_APPEARANCES = 3

POSITION_FEATURES = {
    "GKP": ("saves", "clean_sheets", "clearances", "minutes", "yellow_cards"),
    "DEF": ("clean_sheets", "tackles", "interceptions", "clearances", "passes", "assists"),
    "MID": ("goals", "assists", "shots", "passes", "tackles", "interceptions"),
    "FWD": ("goals", "assists", "shots", "passes", "tackles", "minutes"),
}

FEATURE_LABELS = {
    "minutes": "Minutes / App",
    "goals": "Goals / App",
    "assists": "Assists / App",
    "shots": "Shots / App",
    "passes": "Passes / App",
    "tackles": "Tackles / App",
    "interceptions": "Interceptions / App",
    "clearances": "Clearances / App",
    "clean_sheets": "Clean Sheets / App",
    "saves": "Saves / App",
    "yellow_cards": "Yellow Cards / App",
    "red_cards": "Red Cards / App",
}

POSITION_NAMES = {
    "GKP": "Goalkeeper (GKP)",
    "DEF": "Defender (DEF)",
    "MID": "Midfielder (MID)",
    "FWD": "Forward (FWD)",
}


def normalize_position(position):
    pos = str(position).strip().upper()
    return "GKP" if pos == "GK" else pos


def get_position_features(position):
    pos = normalize_position(position)
    return POSITION_FEATURES.get(pos, POSITION_FEATURES["MID"])


def safe_float(value):
    if value is None:
        return 0.0
    try:
        num = float(value)
        if np.isnan(num) or np.isinf(num) or num < 0:
            return 0.0
        return num
    except (ValueError, TypeError):
        return 0.0


def safe_appearances(player):
    try:
        apps = int(player.appearances)
        return apps if apps > 0 else 0
    except (ValueError, TypeError, AttributeError):
        return 0


def compute_per_appearance_dict(player, features):
    apps = safe_appearances(player)
    stats = getattr(player, "stats", None) or {}
    if apps <= 0:
        return {field: 0.0 for field in features}
    return {field: round(safe_float(stats.get(field, 0)) / apps, 3) for field in features}


def get_eligible_players(players, min_appearances=DEFAULT_MIN_APPEARANCES, position=None):
    target_pos = normalize_position(position) if position and position != "All" else None
    eligible = []
    for player in players or []:
        apps = safe_appearances(player)
        if apps < min_appearances:
            continue
        pos = normalize_position(getattr(player, "position", ""))
        if pos not in POSITION_FEATURES:
            continue
        if target_pos is not None and pos != target_pos:
            continue
        eligible.append(player)
    return eligible


def fit_standard_scaler_numpy(X):
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    safe_std = np.where(std == 0.0, 1.0, std)
    return mean, safe_std


def transform_standard_scaler_numpy(X, mean, std):
    return (X - mean) / std


def knn_nearest_neighbors_numpy(X_candidates_scaled, target_scaled_vec, k):
    diffs = X_candidates_scaled - target_scaled_vec
    distances = np.sqrt(np.sum(diffs ** 2, axis=1))
    sorted_indices = np.argsort(distances, kind="mergesort")[:k]
    sorted_distances = distances[sorted_indices]
    return sorted_distances, sorted_indices


def distance_to_similarity(distance):
    dist = max(0.0, float(distance))
    return round((1.0 / (1.0 + dist)) * 100.0, 1)


def _normalize_against_pool(value, pool_column):
    if len(pool_column) == 0:
        return 0.5
    col_min = float(np.min(pool_column))
    col_max = float(np.max(pool_column))
    if col_max == col_min:
        return 0.5
    less = float(np.sum(pool_column < value))
    equal = float(np.sum(pool_column == value))
    pct = (less + 0.5 * equal) / float(len(pool_column))
    return round(float(np.clip(pct, 0.0, 1.0)), 3)


def find_similar_players_knn(players, selected_player_id, k=DEFAULT_K, min_appearances=DEFAULT_MIN_APPEARANCES):
    if not players:
        return {"error": "Dataset is empty. Add or load player records first."}

    target = None
    for p in players:
        if p.player_id == selected_player_id:
            target = p
            break

    if target is None:
        return {"error": f"Selected player '{selected_player_id}' was not found."}

    target_apps = safe_appearances(target)
    if target_apps < min_appearances:
        return {
            "error": (
                f"{target.name} has {target_apps} appearance(s); at least {min_appearances} "
                "appearances are required for KNN scouting."
            )
        }

    pos = normalize_position(target.position)
    if pos not in POSITION_FEATURES:
        return {"error": f"Unsupported position '{target.position}' for KNN analysis."}

    features = get_position_features(pos)

    same_pos_eligible = get_eligible_players(players, min_appearances=min_appearances, position=pos)
    candidates = [p for p in same_pos_eligible if p.player_id != target.player_id]

    if len(candidates) == 0:
        return {
            "error": (
                f"No other {pos} players with at least {min_appearances} appearances "
                "are available for comparison."
            )
        }

    warning = None
    actual_k = min(k, len(candidates))
    if len(candidates) < k:
        warning = f"Only {len(candidates)} other qualified {pos} player(s) found (showing top {actual_k})."

    target_per_app = compute_per_appearance_dict(target, features)
    candidate_per_apps = [compute_per_appearance_dict(p, features) for p in candidates]

    X_candidates = np.array([[d[f] for f in features] for d in candidate_per_apps], dtype=float)
    X_target = np.array([[target_per_app[f] for f in features]], dtype=float)

    mean, std = fit_standard_scaler_numpy(X_candidates)
    X_candidates_scaled = transform_standard_scaler_numpy(X_candidates, mean, std)
    X_target_scaled = transform_standard_scaler_numpy(X_target, mean, std)

    distances, indices = knn_nearest_neighbors_numpy(X_candidates_scaled, X_target_scaled[0], actual_k)

    neighbors = []
    for rank, (dist, idx) in enumerate(zip(distances, indices), start=1):
        cand = candidates[int(idx)]
        cand_per_app = candidate_per_apps[int(idx)]
        dist_val = round(float(dist), 3)
        neighbors.append({
            "rank": rank,
            "player_id": cand.player_id,
            "name": cand.name,
            "team": cand.team,
            "position": pos,
            "appearances": safe_appearances(cand),
            "distance": dist_val,
            "similarity": distance_to_similarity(dist_val),
            "per_app": cand_per_app,
        })

    neighbor_avg_per_app = {
        feat: round(float(np.mean([nb["per_app"][feat] for nb in neighbors])), 3)
        for feat in features
    }

    all_pool_matrix = np.vstack([X_candidates, X_target])
    radar_target = []
    radar_neighbors_avg = []
    for i, feat in enumerate(features):
        col = all_pool_matrix[:, i]
        radar_target.append(_normalize_against_pool(target_per_app[feat], col))
        radar_neighbors_avg.append(_normalize_against_pool(neighbor_avg_per_app[feat], col))

    for nb in neighbors:
        nb["normalized"] = [
            _normalize_against_pool(nb["per_app"][feat], all_pool_matrix[:, i])
            for i, feat in enumerate(features)
        ]

    return {
        "error": None,
        "warning": warning,
        "position": pos,
        "position_full": POSITION_NAMES.get(pos, pos),
        "features": features,
        "feature_labels": [FEATURE_LABELS.get(f, f) for f in features],
        "target": {
            "player_id": target.player_id,
            "name": target.name,
            "team": target.team,
            "position": pos,
            "appearances": target_apps,
            "per_app": target_per_app,
        },
        "neighbors": neighbors,
        "neighbor_avg_per_app": neighbor_avg_per_app,
        "radar_target": radar_target,
        "radar_neighbors_avg": radar_neighbors_avg,
        "pool_size": len(same_pos_eligible),
    }


if __name__ == "__main__":
    import os
    from models import Player
    from manager import PlayerManager

    X_test_mat = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
    m, s = fit_standard_scaler_numpy(X_test_mat)
    X_norm = transform_standard_scaler_numpy(X_test_mat, m, s)
    assert np.allclose(np.mean(X_norm[:, 0]), 0.0)
    assert np.allclose(np.std(X_norm[:, 0]), 1.0)
    assert np.allclose(X_norm[:, 1], 0.0)

    cand_mat = np.array([[3.0, 4.0], [1.0, 0.0], [0.0, 2.0]])
    dists, idxs = knn_nearest_neighbors_numpy(cand_mat, np.array([0.0, 0.0]), k=3)
    assert list(idxs) == [1, 2, 0]
    assert np.allclose(dists, [1.0, 2.0, 5.0])

    assert find_similar_players_knn([], "ARS-01")["error"] is not None
    p_zero = Player("ARS-01", "Zero Player", "Arsenal", 1, "FWD", appearances=0)
    assert find_similar_players_knn([p_zero], "ARS-01")["error"] is not None

    sample = [
        Player("ARS-09", "Striker A", "Arsenal", 9, "FWD", appearances=10, stats={"goals": 8, "assists": 2, "shots": 30, "minutes": 850}),
        Player("MCI-09", "Striker B", "Manchester City", 9, "FWD", appearances=10, stats={"goals": 7, "assists": 2, "shots": 28, "minutes": 840}),
        Player("LIV-09", "Striker C", "Liverpool", 9, "FWD", appearances=10, stats={"goals": 5, "assists": 4, "shots": 25, "minutes": 800}),
        Player("CHE-09", "Striker D", "Chelsea", 9, "FWD", appearances=10, stats={"goals": 2, "assists": 1, "shots": 15, "minutes": 700}),
    ]
    res_ok = find_similar_players_knn(sample, "ARS-09", k=3, min_appearances=3)
    assert res_ok["error"] is None
    assert len(res_ok["neighbors"]) == 3
    assert all(0.0 <= v <= 1.0 for v in res_ok["radar_target"])
    assert all(0.0 <= v <= 1.0 for v in res_ok["radar_neighbors_avg"])
    assert all(0.0 <= v <= 1.0 for nb in res_ok["neighbors"] for v in nb["normalized"])
    assert [nb["distance"] for nb in res_ok["neighbors"]] == sorted(nb["distance"] for nb in res_ok["neighbors"])

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    mgr = PlayerManager(data_dir, os.path.join(data_dir, "pl_dataset.csv"))
    mgr.load_all()
    p24 = mgr.get_all_players("2024-25")
    fwds = get_eligible_players(p24, min_appearances=3, position="FWD")
    knn_real = find_similar_players_knn(p24, fwds[0].player_id, k=3, min_appearances=3)
    assert knn_real["error"] is None and len(knn_real["neighbors"]) == 3
    print("All manual NumPy KNN scouting and radar normalization checks passed!")
