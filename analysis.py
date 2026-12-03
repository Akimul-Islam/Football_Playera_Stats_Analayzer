# analysis.py - NumPy Per-90 season projection, weighted scoring, and leaderboard ranking

import numpy as np
from models import STAT_FIELDS, POSITIONS, WEIGHTS, MIN_MINUTES, SEASON_MINUTES


# Convert a player's cumulative stats into a NumPy float array
def get_stat_array(player):
    return np.array([player.stats[field] for field in STAT_FIELDS], dtype=float)


# Convert the stat weights for a position into a NumPy float array
def get_weight_array(position):
    weights = WEIGHTS[position]
    return np.array([weights.get(field, 0.0) for field in STAT_FIELDS], dtype=float)


# Project a player's stats to a full 38-match season (3420 minutes) using Per-90 rate
def project_stats(player):
    minutes = player.stats["minutes"]
    if minutes == 0:
        return {field: 0.0 for field in STAT_FIELDS}
    projected = (get_stat_array(player) / minutes) * SEASON_MINUTES
    return {field: round(float(value), 1) for field, value in zip(STAT_FIELDS, projected)}


# Calculate a player's weighted performance score using NumPy dot product
def calculate_score(player):
    minutes = player.stats["minutes"]
    if minutes == 0:
        return 0.0
    projected = (get_stat_array(player) / minutes) * SEASON_MINUTES
    score = np.dot(projected, get_weight_array(player.position))
    return round(float(score), 1)


# Build the ranked leaderboard for "All" or a specific position (players with >= 270 minutes)
def build_leaderboard(players, position="All", min_minutes=MIN_MINUTES):
    eligible = []
    for player in players:
        if player.stats["minutes"] < min_minutes:
            continue
        if position != "All" and player.position != position:
            continue
        eligible.append((player, calculate_score(player)))

    # Find the highest score in each position so ratings scale from 0 to 100
    best_by_pos = {}
    for pos in POSITIONS:
        pos_scores = np.array([sc for pl, sc in eligible if pl.position == pos], dtype=float)
        best_by_pos[pos] = float(np.max(pos_scores)) if len(pos_scores) > 0 else 0.0

    rows = []
    for player, score in eligible:
        pos_best = best_by_pos[player.position]
        rating = 0.0 if pos_best <= 0 else round((score / pos_best) * 100.0, 1)
        projected = project_stats(player)

        rows.append({
            "rank": 0,
            "player_id": player.player_id,
            "name": player.name,
            "team": player.team,
            "position": player.position,
            "appearances": player.appearances,
            "minutes": player.stats["minutes"],
            "goals": player.stats["goals"],
            "assists": player.stats["assists"],
            "shots": player.stats["shots"],
            "passes": player.stats["passes"],
            "tackles": player.stats["tackles"],
            "interceptions": player.stats["interceptions"],
            "clearances": player.stats["clearances"],
            "clean_sheets": player.stats["clean_sheets"],
            "saves": player.stats["saves"],
            "yellow_cards": player.stats["yellow_cards"],
            "red_cards": player.stats["red_cards"],
            "proj_goals": projected["goals"],
            "proj_assists": projected["assists"],
            "score": score,
            "rating": rating,
        })

    rows.sort(key=lambda r: (-r["rating"], -r["score"]))
    for index, row in enumerate(rows, start=1):
        row["rank"] = index
    return rows
