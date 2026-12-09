import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from models import STAT_FIELDS

K_OPTIONS = (1, 3, 5, 7, 9)
DEFAULT_K = 3
DEFAULT_MIN_APPEARANCES = 3
DEFAULT_CLUSTERS = 3

POSITION_ORDER = ("GKP", "DEF", "MID", "FWD")

POSITION_FEATURES = {
    "GKP": ("saves", "clean_sheets", "clearances", "minutes", "yellow_cards"),
    "DEF": ("clean_sheets", "tackles", "interceptions", "clearances", "passes", "assists"),
    "MID": ("goals", "assists", "shots", "passes", "tackles", "interceptions"),
    "FWD": ("goals", "assists", "shots", "passes", "tackles", "minutes"),
}

CLASSIFICATION_FEATURES = (
    "minutes",
    "goals",
    "assists",
    "shots",
    "passes",
    "tackles",
    "interceptions",
    "clearances",
    "clean_sheets",
    "saves",
)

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

SHORT_FEATURE_LABELS = {
    "minutes": "Min/App",
    "goals": "Goals/App",
    "assists": "Ast/App",
    "shots": "Shots/App",
    "passes": "Pass/App",
    "tackles": "Tkl/App",
    "interceptions": "Int/App",
    "clearances": "Clr/App",
    "clean_sheets": "CS/App",
    "saves": "Saves/App",
    "yellow_cards": "YC/App",
    "red_cards": "RC/App",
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
        if not np.isfinite(num) or num < 0:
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


def build_per_appearance_dataframe(players, min_appearances=DEFAULT_MIN_APPEARANCES, position=None):
    eligible = get_eligible_players(players, min_appearances=min_appearances, position=position)
    columns = ["player_id", "name", "team", "position", "appearances"] + list(STAT_FIELDS)
    if not eligible:
        return pd.DataFrame(columns=columns)

    rows = []
    for player in eligible:
        apps = safe_appearances(player)
        stats = getattr(player, "stats", None) or {}
        row = {
            "player_id": player.player_id,
            "name": player.name,
            "team": player.team,
            "position": normalize_position(player.position),
            "appearances": apps,
        }
        for field in STAT_FIELDS:
            row[field] = round(safe_float(stats.get(field, 0)) / apps, 3)
        rows.append(row)

    return pd.DataFrame(rows, columns=columns)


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
        return {"error": "No player records available."}

    target = None
    for p in players:
        if p.player_id == selected_player_id:
            target = p
            break

    if target is None:
        return {"error": f"Player '{selected_player_id}' was not found."}

    target_apps = safe_appearances(target)
    if target_apps < min_appearances:
        return {
            "error": f"{target.name} has {target_apps} appearance(s); minimum required is {min_appearances}."
        }

    pos = normalize_position(target.position)
    if pos not in POSITION_FEATURES:
        return {"error": f"Unsupported position '{target.position}'."}

    features = get_position_features(pos)
    feat_list = list(features)
    df = build_per_appearance_dataframe(players, min_appearances=min_appearances, position=pos)

    target_df = df[df["player_id"] == target.player_id]
    candidates_df = df[df["player_id"] != target.player_id].reset_index(drop=True)

    if target_df.empty or candidates_df.empty:
        return {
            "error": f"No other qualified {pos} players available for comparison."
        }

    actual_k = min(int(k), len(candidates_df))
    warning = None
    if len(candidates_df) < int(k):
        warning = f"Showing {actual_k} of {k} requested neighbours ({len(candidates_df)} available)."

    X_candidates = candidates_df[feat_list].to_numpy(dtype=float, copy=True)
    X_target = target_df[feat_list].to_numpy(dtype=float, copy=True)

    scaler = StandardScaler()
    X_candidates_scaled = scaler.fit_transform(X_candidates)
    X_target_scaled = scaler.transform(X_target)

    nn = NearestNeighbors(n_neighbors=actual_k, metric="euclidean")
    nn.fit(X_candidates_scaled)
    distances_arr, indices_arr = nn.kneighbors(X_target_scaled)

    distances = distances_arr[0]
    indices = indices_arr[0]

    target_row = target_df.iloc[0]
    target_per_app = {f: round(float(target_row[f]), 3) for f in features}

    neighbors = []
    for rank, (dist, idx) in enumerate(zip(distances, indices), start=1):
        cand_row = candidates_df.iloc[int(idx)]
        dist_val = round(float(dist), 3)
        cand_per_app = {f: round(float(cand_row[f]), 3) for f in features}
        neighbors.append({
            "rank": rank,
            "player_id": str(cand_row["player_id"]),
            "name": str(cand_row["name"]),
            "team": str(cand_row["team"]),
            "position": pos,
            "appearances": int(cand_row["appearances"]),
            "distance": dist_val,
            "similarity": distance_to_similarity(dist_val),
            "per_app": cand_per_app,
        })

    neighbor_avg_per_app = {
        feat: round(float(np.mean([nb["per_app"][feat] for nb in neighbors])), 3)
        for feat in features
    }

    all_pool_matrix = df[feat_list].to_numpy(dtype=float, copy=True)
    radar_target = []
    radar_neighbors_avg = []
    for i, feat in enumerate(features):
        col = all_pool_matrix[:, i]
        radar_target.append(_normalize_against_pool(target_per_app[feat], col))
        radar_neighbors_avg.append(_normalize_against_pool(neighbor_avg_per_app[feat], col))

    return {
        "error": None,
        "warning": warning,
        "k_requested": int(k),
        "k_used": actual_k,
        "position": pos,
        "position_full": POSITION_NAMES.get(pos, pos),
        "features": features,
        "feature_labels": [FEATURE_LABELS.get(f, f) for f in features],
        "short_labels": [SHORT_FEATURE_LABELS.get(f, f) for f in features],
        "target": {
            "player_id": str(target_row["player_id"]),
            "name": str(target_row["name"]),
            "team": str(target_row["team"]),
            "position": pos,
            "appearances": int(target_row["appearances"]),
            "per_app": target_per_app,
        },
        "neighbors": neighbors,
        "neighbor_avg_per_app": neighbor_avg_per_app,
        "radar_target": radar_target,
        "radar_neighbors_avg": radar_neighbors_avg,
        "pool_size": len(df),
    }


def compute_kmeans_clusters(
    players,
    selected_player_id,
    n_clusters=DEFAULT_CLUSTERS,
    min_appearances=DEFAULT_MIN_APPEARANCES,
):
    if not players:
        return {"error": "No player records available."}

    target = None
    for p in players:
        if p.player_id == selected_player_id:
            target = p
            break

    if target is None:
        return {"error": f"Player '{selected_player_id}' was not found."}

    pos = normalize_position(target.position)
    if pos not in POSITION_FEATURES:
        return {"error": f"Unsupported position '{target.position}'."}

    features = get_position_features(pos)
    feat_list = list(features)
    df = build_per_appearance_dataframe(players, min_appearances=min_appearances, position=pos)

    if len(df) < 2 or not (df["player_id"] == target.player_id).any():
        return {"error": f"Insufficient qualified {pos} players for clustering."}

    X = df[feat_list].to_numpy(dtype=float, copy=True)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    unique_count = len(np.unique(np.round(X_scaled, 6), axis=0))
    actual_clusters = min(int(n_clusters), len(df), max(1, unique_count))
    if actual_clusters < 2:
        return {"error": f"Not enough distinct {pos} profiles for K-Means clustering."}

    km = KMeans(n_clusters=actual_clusters, random_state=42, n_init=10)
    raw_labels = km.fit_predict(X_scaled)

    df = df.copy()
    df["raw_cluster"] = raw_labels
    primary_feat = feat_list[0]
    order_series = df.groupby("raw_cluster")[primary_feat].mean().sort_values(ascending=False)
    label_remap = {int(old_c): new_c for new_c, old_c in enumerate(order_series.index)}

    df["cluster"] = df["raw_cluster"].map(label_remap).astype(int)

    reordered_centers = np.zeros_like(km.cluster_centers_)
    for old_c, new_c in label_remap.items():
        reordered_centers[new_c] = km.cluster_centers_[old_c]

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    centroid_coords = pca.transform(reordered_centers)
    explained_var = [round(float(v) * 100.0, 1) for v in pca.explained_variance_ratio_]

    df["pc1"] = coords[:, 0]
    df["pc2"] = coords[:, 1]

    grouped_means = df.groupby("cluster")[feat_list].mean()
    grouped_counts = df.groupby("cluster").size()

    cluster_summaries = []
    for c_id in range(actual_clusters):
        means_dict = {f: round(float(grouped_means.loc[c_id, f]), 2) for f in features}
        cluster_summaries.append({
            "cluster_id": c_id,
            "label": f"Cluster {c_id + 1}",
            "count": int(grouped_counts.loc[c_id]),
            "means": means_dict,
        })

    points = []
    selected_cluster = None
    for _, row in df.iterrows():
        c_id = int(row["cluster"])
        pid = str(row["player_id"])
        if pid == target.player_id:
            selected_cluster = c_id
        points.append({
            "player_id": pid,
            "name": str(row["name"]),
            "team": str(row["team"]),
            "cluster": c_id,
            "pc1": float(row["pc1"]),
            "pc2": float(row["pc2"]),
        })

    centroids = [
        {
            "cluster": c_id,
            "label": f"Cluster {c_id + 1}",
            "pc1": float(centroid_coords[c_id, 0]),
            "pc2": float(centroid_coords[c_id, 1]),
        }
        for c_id in range(actual_clusters)
    ]

    return {
        "error": None,
        "position": pos,
        "n_clusters": actual_clusters,
        "features": features,
        "short_labels": [SHORT_FEATURE_LABELS.get(f, f) for f in features],
        "selected_cluster": selected_cluster,
        "selected_cluster_label": f"Cluster {selected_cluster + 1}" if selected_cluster is not None else "-",
        "points": points,
        "centroids": centroids,
        "explained_variance": explained_var,
        "cluster_summaries": cluster_summaries,
        "inertia": round(float(km.inertia_), 2),
    }


def compute_position_confusion_matrix(players, k=DEFAULT_K, min_appearances=DEFAULT_MIN_APPEARANCES):
    df = build_per_appearance_dataframe(players, min_appearances=min_appearances, position=None)
    if len(df) < 6:
        return {"error": "Insufficient qualified players for position classification."}

    class_counts = df["position"].value_counts()
    if len(class_counts) < 2:
        return {"error": "At least two positions are required for confusion matrix."}

    feat_list = list(CLASSIFICATION_FEATURES)
    X = df[feat_list].to_numpy(dtype=float, copy=True)
    y = df["position"].to_numpy(dtype=str)

    min_class_count = int(class_counts.min())
    if min_class_count >= 2:
        n_splits = min(5, min_class_count)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        min_train_size = len(df) - int(np.ceil(len(df) / n_splits))
        cv_label = f"{n_splits}-Fold CV"
    else:
        cv = LeaveOneOut()
        min_train_size = len(df) - 1
        cv_label = "LOOCV"

    effective_k = min(int(k), max(1, min_train_size))
    if effective_k % 2 == 0 and effective_k > 1:
        effective_k -= 1

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=effective_k, metric="euclidean")),
    ])

    y_pred = cross_val_predict(pipeline, X, y, cv=cv)

    labels = list(POSITION_ORDER)
    cm = confusion_matrix(y, y_pred, labels=labels)
    accuracy = round(float(accuracy_score(y, y_pred)) * 100.0, 1)
    prec, rec, f1, supp = precision_recall_fscore_support(
        y, y_pred, labels=labels, zero_division=0
    )

    per_class = []
    for idx, pos in enumerate(labels):
        per_class.append({
            "position": pos,
            "precision": round(float(prec[idx]) * 100.0, 1),
            "recall": round(float(rec[idx]) * 100.0, 1),
            "f1": round(float(f1[idx]) * 100.0, 1),
            "support": int(supp[idx]),
        })

    predictions_by_id = {
        str(pid): str(pred) for pid, pred in zip(df["player_id"], y_pred)
    }

    return {
        "error": None,
        "labels": labels,
        "matrix": cm,
        "accuracy": accuracy,
        "k_used": effective_k,
        "cv_label": cv_label,
        "sample_count": len(df),
        "per_class": per_class,
        "predictions_by_id": predictions_by_id,
    }


if __name__ == "__main__":
    import os
    from models import Player
    from manager import PlayerManager

    assert find_similar_players_knn([], "ARS-01")["error"] is not None
    p_zero = Player("ARS-01", "Zero Player", "Arsenal", 1, "FWD", appearances=0)
    assert find_similar_players_knn([p_zero], "ARS-01")["error"] is not None

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    mgr = PlayerManager(data_dir, os.path.join(data_dir, "pl_dataset.csv"))
    mgr.load_all()
    p24 = mgr.get_all_players("2024-25")

    fwds = get_eligible_players(p24, min_appearances=3, position="FWD")
    for k_val in K_OPTIONS:
        res = find_similar_players_knn(p24, fwds[0].player_id, k=k_val, min_appearances=3)
        assert res["error"] is None
        assert len(res["neighbors"]) == k_val
        assert all(0.0 <= v <= 1.0 for v in res["radar_target"])
        assert all(0.0 <= v <= 1.0 for v in res["radar_neighbors_avg"])

    km_res = compute_kmeans_clusters(p24, fwds[0].player_id, n_clusters=3, min_appearances=3)
    assert km_res["error"] is None
    assert km_res["n_clusters"] == 3
    assert len(km_res["cluster_summaries"]) == 3

    cm_res = compute_position_confusion_matrix(p24, k=5, min_appearances=3)
    assert cm_res["error"] is None
    assert cm_res["matrix"].shape == (4, 4)
    assert 0.0 <= cm_res["accuracy"] <= 100.0
    print(f"All ML checks passed! 5-Fold KNN Accuracy (K=5): {cm_res['accuracy']}%")
