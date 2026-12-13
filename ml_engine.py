from collections import Counter
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from models import (
    DEFAULT_PROJECTION_MODE,
    MIN_APPEARANCES,
    ML_MIN_MINUTES,
    POSITIONS,
    PROJECTION_38_APPS,
    PROJECTION_MODES,
    PROJECTION_PER90_MINS,
    TIER_NAMES,
    TOTAL_MATCHDAYS,
)

K_EVAL_OPTIONS = (3, 5, 7, 9)
DEFAULT_KNN_K = 5
DEFAULT_CLUSTERS = 3
RANDOM_SEED = 42

POSITION_FEATURE_SPECS = {
    "GKP": (
        ("saves_rate", 1.0),
        ("clean_sheets_rate", 1.0),
        ("clearances_rate", 1.0),
        ("discipline_rate", -1.0),
    ),
    "DEF": (
        ("clean_sheets_rate", 1.0),
        ("tackles_rate", 1.0),
        ("clearances_rate", 1.0),
        ("goals_rate", 1.0),
        ("assists_rate", 1.0),
        ("discipline_rate", -1.0),
    ),
    "MID": (
        ("goals_rate", 1.0),
        ("assists_rate", 1.0),
        ("shots_rate", 1.0),
        ("tackles_rate", 1.0),
        ("clean_sheets_rate", 1.0),
        ("discipline_rate", -1.0),
    ),
    "FWD": (
        ("goals_rate", 1.0),
        ("assists_rate", 1.0),
        ("shots_rate", 1.0),
        ("tackles_rate", 1.0),
        ("discipline_rate", -1.0),
    ),
}

ALL_CLASSIFICATION_FEATURES = (
    "goals_rate",
    "assists_rate",
    "shots_rate",
    "tackles_rate",
    "clearances_rate",
    "clean_sheets_rate",
    "saves_rate",
    "discipline_rate",
)

FEATURE_BASE_NAMES = {
    "goals_rate": "Goals",
    "assists_rate": "Assists",
    "shots_rate": "Shots",
    "tackles_rate": "Tackles",
    "clearances_rate": "Clearances",
    "clean_sheets_rate": "Clean Sheets",
    "saves_rate": "Saves",
    "discipline_rate": "Discipline Penalty",
}


def get_feature_display_name(feature_key, mode=DEFAULT_PROJECTION_MODE):
    base = FEATURE_BASE_NAMES.get(feature_key, feature_key)
    suffix = " / 90" if mode == PROJECTION_PER90_MINS else " (38-Match Proj.)"
    return base + suffix


def compute_player_rate_dict(player, mode=DEFAULT_PROJECTION_MODE):
    stats = getattr(player, "stats", None) or {}
    apps = float(getattr(player, "appearances", 0) or 0)
    minutes = float(stats.get("minutes", 0) or 0)
    yc = float(stats.get("yellow_cards", 0) or 0)
    rc = float(stats.get("red_cards", 0) or 0)
    discipline_raw = yc + 3.0 * rc

    if mode == PROJECTION_PER90_MINS:
        denom = minutes
        scale = 90.0
    else:
        denom = apps
        scale = float(TOTAL_MATCHDAYS)

    if denom <= 0:
        return {
            "goals_rate": 0.0,
            "assists_rate": 0.0,
            "shots_rate": 0.0,
            "tackles_rate": 0.0,
            "clearances_rate": 0.0,
            "clean_sheets_rate": 0.0,
            "saves_rate": 0.0,
            "discipline_rate": 0.0,
            "discipline_penalty": discipline_raw,
        }

    factor = scale / denom
    return {
        "goals_rate": float(stats.get("goals", 0) or 0) * factor,
        "assists_rate": float(stats.get("assists", 0) or 0) * factor,
        "shots_rate": float(stats.get("shots", 0) or 0) * factor,
        "tackles_rate": float(stats.get("tackles", 0) or 0) * factor,
        "clearances_rate": float(stats.get("clearances", 0) or 0) * factor,
        "clean_sheets_rate": float(stats.get("clean_sheets", 0) or 0) * factor,
        "saves_rate": float(stats.get("saves", 0) or 0) * factor,
        "discipline_rate": discipline_raw * factor,
        "discipline_penalty": discipline_raw,
    }


def is_qualified_for_mode(player, mode=DEFAULT_PROJECTION_MODE):
    apps = int(getattr(player, "appearances", 0) or 0)
    mins = int((getattr(player, "stats", None) or {}).get("minutes", 0) or 0)
    if mode == PROJECTION_PER90_MINS:
        return mins >= ML_MIN_MINUTES
    return apps >= MIN_APPEARANCES


def build_feature_dataframe(players, mode=DEFAULT_PROJECTION_MODE, position=None):
    cols = [
        "player_id",
        "name",
        "team",
        "position",
        "appearances",
        "minutes",
        "discipline_penalty",
    ] + list(ALL_CLASSIFICATION_FEATURES)

    rows = []
    for p in players or []:
        if not is_qualified_for_mode(p, mode=mode):
            continue
        pos = str(p.position).strip().upper()
        if pos == "GK":
            pos = "GKP"
        if pos not in POSITIONS:
            continue
        if position and position != "All" and pos != position:
            continue

        mins = int(p.stats.get("minutes", 0) or 0)
        rates = compute_player_rate_dict(p, mode=mode)
        row = {
            "player_id": p.player_id,
            "name": p.name,
            "team": p.team,
            "position": pos,
            "appearances": int(p.appearances),
            "minutes": mins,
            "discipline_penalty": rates["discipline_penalty"],
        }
        for feat in ALL_CLASSIFICATION_FEATURES:
            row[feat] = rates[feat]
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows, columns=cols)


def _compute_classification_metrics(y_true, y_pred, label_ids, label_names):
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)
    acc = round(float(accuracy_score(y_true, y_pred)) * 100.0, 2)
    macro_p = round(
        float(precision_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0)) * 100.0,
        2,
    )
    macro_r = round(
        float(recall_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0)) * 100.0,
        2,
    )
    macro_f1 = round(
        float(f1_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0)) * 100.0,
        2,
    )
    weighted_f1 = round(
        float(f1_score(y_true, y_pred, labels=label_ids, average="weighted", zero_division=0)) * 100.0,
        2,
    )

    prec, rec, f1, supp = precision_recall_fscore_support(
        y_true, y_pred, labels=label_ids, zero_division=0
    )
    per_class = []
    for idx, name in enumerate(label_names):
        per_class.append({
            "label_id": label_ids[idx],
            "class_name": name,
            "precision": round(float(prec[idx]) * 100.0, 2),
            "recall": round(float(rec[idx]) * 100.0, 2),
            "f1": round(float(f1[idx]) * 100.0, 2),
            "support": int(supp[idx]),
        })

    return {
        "n_eval": int(len(y_true)),
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "confusion_matrix": cm,
        "per_class": per_class,
    }


def make_knn_pipeline(k):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=int(k), weights="distance", metric="euclidean")),
    ])


class MLEngine:
    def __init__(self, mode=DEFAULT_PROJECTION_MODE, default_k=DEFAULT_KNN_K):
        self.mode = mode if mode in PROJECTION_MODES else DEFAULT_PROJECTION_MODE
        self.default_k = default_k
        self.training_players = []
        self.training_df = pd.DataFrame()
        self.position_models = {}
        self.is_fitted = False

    @staticmethod
    def get_position_features(position):
        specs = POSITION_FEATURE_SPECS[position]
        features = [s[0] for s in specs]
        polarities = np.array([s[1] for s in specs], dtype=float)
        return features, polarities

    def fit(self, training_players, mode=None):
        if mode in PROJECTION_MODES:
            self.mode = mode
        self.training_players = list(training_players or [])
        self.training_df = build_feature_dataframe(self.training_players, mode=self.mode)
        self.position_models.clear()

        for pos in POSITIONS:
            df_pos = self.training_df[self.training_df["position"] == pos].reset_index(drop=True)
            if len(df_pos) < 3:
                continue

            features, polarities = self.get_position_features(pos)
            X = df_pos[features].to_numpy(dtype=float, copy=True)

            scaler = StandardScaler()
            Z = scaler.fit_transform(X)

            unique_rows = len(np.unique(np.round(Z, 6), axis=0))
            n_clusters = min(DEFAULT_CLUSTERS, len(df_pos), max(1, unique_rows))
            if n_clusters < 3:
                continue

            km = KMeans(n_clusters=3, n_init=10, random_state=RANDOM_SEED)
            raw_clusters = km.fit_predict(Z)

            raw_centers = km.cluster_centers_
            qualities = raw_centers @ polarities
            sorted_raw_ids = list(np.argsort(qualities, kind="mergesort"))
            remap = {int(raw_id): tier_id for tier_id, raw_id in enumerate(sorted_raw_ids)}

            y_tier = np.array([remap[int(c)] for c in raw_clusters], dtype=int)
            ordered_centers = np.zeros_like(raw_centers)
            for raw_id, tier_id in remap.items():
                ordered_centers[tier_id] = raw_centers[raw_id]

            c_low = ordered_centers[0]
            c_elite = ordered_centers[2]
            axis_diff = c_elite - c_low
            axis_norm = float(np.linalg.norm(axis_diff))
            if axis_norm > 1e-9:
                u_vec = axis_diff / axis_norm
            else:
                u_vec = polarities / float(np.linalg.norm(polarities))

            raw_ml_scores = (Z - c_low) @ u_vec
            raw_min = float(np.min(raw_ml_scores))
            raw_max = float(np.max(raw_ml_scores))

            nn_k = min(max(14, self.default_k + 5), len(Z))
            nn_model = NearestNeighbors(n_neighbors=nn_k, metric="euclidean")
            nn_model.fit(Z)

            pca = PCA(n_components=2, random_state=RANDOM_SEED)
            coords_2d = pca.fit_transform(Z)
            centers_2d = pca.transform(ordered_centers)
            explained_var = [round(float(v) * 100.0, 2) for v in pca.explained_variance_ratio_]

            df_labeled = df_pos.copy()
            df_labeled["tier_id"] = y_tier
            df_labeled["tier_label"] = [TIER_NAMES[int(t)] for t in y_tier]
            df_labeled["raw_ml"] = raw_ml_scores
            df_labeled["pc1"] = coords_2d[:, 0]
            df_labeled["pc2"] = coords_2d[:, 1]

            identity_keys = [
                (str(r["name"]).strip().lower(), str(r["team"]).strip().lower())
                for _, r in df_labeled.iterrows()
            ]

            self.position_models[pos] = {
                "position": pos,
                "features": features,
                "polarities": polarities,
                "scaler": scaler,
                "kmeans": km,
                "inertia": round(float(km.inertia_), 2),
                "ordered_centers": ordered_centers,
                "c_low": c_low,
                "c_elite": c_elite,
                "u_vec": u_vec,
                "raw_min": raw_min,
                "raw_max": raw_max,
                "nn_model": nn_model,
                "identity_keys": identity_keys,
                "df": df_labeled,
                "X": X,
                "Z": Z,
                "y_tier": y_tier,
                "pca": pca,
                "centers_2d": centers_2d,
                "explained_variance": explained_var,
            }

        self.is_fitted = len(self.position_models) > 0
        return self.is_fitted

    def _compute_unclipped_score(self, z_vec, model_info):
        raw_val = float(np.dot(z_vec - model_info["c_low"], model_info["u_vec"]))
        r_min = model_info["raw_min"]
        r_max = model_info["raw_max"]
        if r_max <= r_min + 1e-9:
            return 50.0, 50.0
        exact_score = 100.0 * (raw_val - r_min) / (r_max - r_min)
        return exact_score, round(float(exact_score), 1)

    def _predict_tier_leave_one_out(self, z_vec, player_key, model_info, k=None):
        k_target = int(k or self.default_k)
        Z = model_info["Z"]
        y_tier = model_info["y_tier"]
        id_keys = model_info["identity_keys"]

        n_query = min(k_target + 4, len(Z))
        dists, idxs = model_info["nn_model"].kneighbors(
            z_vec.reshape(1, -1), n_neighbors=n_query
        )

        peers = []
        seen_peer_keys = {player_key}
        for dist, idx in zip(dists[0], idxs[0]):
            cand_idx = int(idx)
            cand_key = id_keys[cand_idx]
            if cand_key in seen_peer_keys:
                continue
            seen_peer_keys.add(cand_key)
            peers.append((float(dist), int(y_tier[cand_idx])))
            if len(peers) >= k_target:
                break

        if not peers:
            return 0, "Developing", 0.0

        has_zero_dist = any(d <= 1e-12 for d, _ in peers)
        if has_zero_dist:
            weights = [1.0 if d <= 1e-12 else 0.0 for d, _ in peers]
        else:
            weights = [1.0 / d for d, _ in peers]

        total_w = float(sum(weights))
        if total_w <= 0:
            return 0, "Developing", 0.0

        votes = {0: 0.0, 1: 0.0, 2: 0.0}
        for (_, t_id), w in zip(peers, weights):
            votes[t_id] += w / total_w

        best_tier = max((0, 1, 2), key=lambda c: (round(votes[c], 12), c))
        conf_pct = round(float(votes[best_tier]) * 100.0, 1)
        return best_tier, TIER_NAMES.get(best_tier, "Developing"), conf_pct

    def score_players(self, players, k=None):
        results = {}
        for p in players or []:
            apps = int(getattr(p, "appearances", 0) or 0)
            mins = int((getattr(p, "stats", None) or {}).get("minutes", 0) or 0)
            pos = str(p.position).strip().upper()
            if pos == "GK":
                pos = "GKP"
            model_info = self.position_models.get(pos)

            has_activity = (mins > 0) if self.mode == PROJECTION_PER90_MINS else (apps > 0)
            if not has_activity or model_info is None:
                results[p.player_id] = {
                    "tier_id": 0,
                    "tier_label": "Developing",
                    "confidence": 0.0,
                    "ml_score": 0.0,
                    "ml_score_raw": -1e9,
                }
                continue

            rates = compute_player_rate_dict(p, mode=self.mode)
            x_vec = np.array([[rates[f] for f in model_info["features"]]], dtype=float)
            z_vec = model_info["scaler"].transform(x_vec)[0]

            player_key = (p.name.strip().lower(), p.team.strip().lower())
            tier_id, tier_label, confidence = self._predict_tier_leave_one_out(
                z_vec, player_key, model_info, k=k
            )
            exact_score, display_score = self._compute_unclipped_score(z_vec, model_info)

            results[p.player_id] = {
                "tier_id": tier_id,
                "tier_label": tier_label,
                "confidence": confidence,
                "ml_score": display_score,
                "ml_score_raw": exact_score,
            }
        return results

    def find_similar_players(self, player, top_n=3):
        apps = int(getattr(player, "appearances", 0) or 0)
        mins = int((getattr(player, "stats", None) or {}).get("minutes", 0) or 0)
        pos = str(player.position).strip().upper()
        if pos == "GK":
            pos = "GKP"
        model_info = self.position_models.get(pos)

        has_activity = (mins > 0) if self.mode == PROJECTION_PER90_MINS else (apps > 0)
        if not has_activity or model_info is None:
            return []

        rates = compute_player_rate_dict(player, mode=self.mode)
        x_vec = np.array([[rates[f] for f in model_info["features"]]], dtype=float)
        z_vec = model_info["scaler"].transform(x_vec)

        n_query = min(top_n + 4, len(model_info["Z"]))
        dists, idxs = model_info["nn_model"].kneighbors(z_vec, n_neighbors=n_query)
        df_pool = model_info["df"]

        matches = []
        seen_names = {(player.name.strip().lower(), player.team.strip().lower())}
        for dist, idx in zip(dists[0], idxs[0]):
            row = df_pool.iloc[int(idx)]
            key = (str(row["name"]).strip().lower(), str(row["team"]).strip().lower())
            if key in seen_names:
                continue
            seen_names.add(key)
            d_val = round(float(dist), 3)
            sim_pct = round((1.0 / (1.0 + max(0.0, d_val))) * 100.0, 1)
            matches.append({
                "player_id": str(row["player_id"]),
                "name": str(row["name"]),
                "team": str(row["team"]),
                "position": pos,
                "distance": d_val,
                "similarity": sim_pct,
                "tier_label": str(row["tier_label"]),
            })
            if len(matches) >= top_n:
                break
        return matches

    def evaluate_scope(self, scope="ALL", k=DEFAULT_KNN_K):
        if not self.is_fitted or self.training_df.empty:
            return {"error": "ML Engine has insufficient completed-season data to evaluate."}

        scope_key = str(scope).strip().upper()
        if scope_key in ("ALL PLAYERS", "ALL"):
            scope_key = "ALL"

        if scope_key == "ALL":
            df = self.training_df.reset_index(drop=True)
            if len(df) < 12:
                return {"error": "Insufficient players for All-Players evaluation."}
            features = list(ALL_CLASSIFICATION_FEATURES)
            X = df[features].to_numpy(dtype=float, copy=True)
            y = df["position"].to_numpy(dtype=str)
            label_ids = list(POSITIONS)
            label_names = list(POSITIONS)
            task_title = f"All Players — 4-Class Position Classifier ({self.mode})"
        else:
            model_info = self.position_models.get(scope_key)
            if model_info is None:
                return {"error": f"Insufficient training records for position {scope_key}."}
            df = model_info["df"]
            features = model_info["features"]
            X = model_info["X"]
            y = model_info["y_tier"]
            label_ids = [0, 1, 2]
            label_names = [TIER_NAMES[0], TIER_NAMES[1], TIER_NAMES[2]]
            task_title = f"{scope_key} — K-Means Tier Classifier ({self.mode})"

        counts = Counter(y.tolist())
        min_class_count = min(counts.values()) if counts else 0
        stratify_split = y if min_class_count >= 2 else None

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=RANDOM_SEED,
            stratify=stratify_split,
        )

        k_reg = min(int(k), len(X_train))
        reg_pipe = make_knn_pipeline(k_reg)
        reg_pipe.fit(X_train, y_train)
        y_pred_reg = reg_pipe.predict(X_test)
        regular_metrics = _compute_classification_metrics(y_test, y_pred_reg, label_ids, label_names)

        n_splits = min(10, len(X))
        if min_class_count >= n_splits:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
            cv_method = f"{n_splits}-Fold StratifiedKFold"
            is_fallback = False
        else:
            cv = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
            cv_method = f"{n_splits}-Fold KFold (min class = {min_class_count} < {n_splits})"
            is_fallback = True

        min_fold_train = len(X) - int(np.ceil(len(X) / n_splits))
        k_cv = min(int(k), max(1, min_fold_train))
        cv_pipe = make_knn_pipeline(k_cv)
        y_pred_cv = cross_val_predict(cv_pipe, X, y, cv=cv)
        cv_metrics = _compute_classification_metrics(y, y_pred_cv, label_ids, label_names)

        metric_keys = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")
        deltas = {
            m_key: round(cv_metrics[m_key] - regular_metrics[m_key], 2)
            for m_key in metric_keys
        }

        scatter_data = self.get_scatter_data(scope_key)

        return {
            "error": None,
            "mode": self.mode,
            "scope": scope_key,
            "task_title": task_title,
            "k": int(k),
            "n_total": int(len(X)),
            "n_test_regular": int(len(y_test)),
            "min_class_count": int(min_class_count),
            "class_counts": {str(lbl): int(counts.get(lbl, 0)) for lbl in label_ids},
            "label_ids": label_ids,
            "label_names": label_names,
            "features": features,
            "cv_method": cv_method,
            "is_kfold_fallback": is_fallback,
            "regular": regular_metrics,
            "cv10": cv_metrics,
            "deltas": deltas,
            "scatter": scatter_data,
        }

    def get_scatter_data(self, scope="FWD"):
        scope_key = str(scope).strip().upper()
        if scope_key in ("ALL PLAYERS", "ALL"):
            if self.training_df.empty:
                return None
            df = self.training_df.reset_index(drop=True)
            X = df[list(ALL_CLASSIFICATION_FEATURES)].to_numpy(dtype=float, copy=True)
            Z = StandardScaler().fit_transform(X)
            pca = PCA(n_components=2, random_state=RANDOM_SEED)
            coords = pca.fit_transform(Z)
            ev = [round(float(v) * 100.0, 2) for v in pca.explained_variance_ratio_]

            groups = []
            centroids = []
            for pos in POSITIONS:
                mask = (df["position"] == pos).to_numpy()
                if not np.any(mask):
                    continue
                pts = coords[mask]
                names = df.loc[mask, "name"].tolist()
                groups.append({
                    "label": pos,
                    "pc1": pts[:, 0].tolist(),
                    "pc2": pts[:, 1].tolist(),
                    "names": names,
                })
                mean_pt = np.mean(pts, axis=0)
                centroids.append({
                    "label": f"{pos} Mean",
                    "pc1": float(mean_pt[0]),
                    "pc2": float(mean_pt[1]),
                })

            return {
                "mode": "ALL",
                "title": f"All Qualified Players — 2D PCA Feature Space ({self.mode})",
                "explained_variance": ev,
                "groups": groups,
                "centroids": centroids,
                "axis_arrow": None,
            }

        model_info = self.position_models.get(scope_key)
        if model_info is None:
            return None

        df = model_info["df"]
        centers_2d = model_info["centers_2d"]
        ev = model_info["explained_variance"]

        groups = []
        centroids = []
        for tier_id in (0, 1, 2):
            tier_name = TIER_NAMES[tier_id]
            sub = df[df["tier_id"] == tier_id]
            groups.append({
                "tier_id": tier_id,
                "label": f"{tier_id}: {tier_name} (n={len(sub)})",
                "pc1": sub["pc1"].tolist(),
                "pc2": sub["pc2"].tolist(),
                "names": sub["name"].tolist(),
            })
            centroids.append({
                "tier_id": tier_id,
                "label": f"{tier_name} Centroid",
                "pc1": float(centers_2d[tier_id, 0]),
                "pc2": float(centers_2d[tier_id, 1]),
            })

        return {
            "mode": "POSITION",
            "position": scope_key,
            "title": f"{scope_key} — K-Means Clusters (K=3), Centroids & Learned Axis u ({self.mode})",
            "explained_variance": ev,
            "inertia": model_info["inertia"],
            "groups": groups,
            "centroids": centroids,
            "axis_arrow": {
                "x_start": float(centers_2d[0, 0]),
                "y_start": float(centers_2d[0, 1]),
                "x_end": float(centers_2d[2, 0]),
                "y_end": float(centers_2d[2, 1]),
            },
        }
