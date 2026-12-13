import numpy as np
from models import (
    DEFAULT_PROJECTION_MODE,
    MIN_APPEARANCES,
    ML_MIN_MINUTES,
    PROJECTION_PER90_MINS,
    STAT_FIELDS,
    TOTAL_MATCHDAYS,
)


def get_stat_array(player):
    return np.array([player.stats[field] for field in STAT_FIELDS], dtype=float)


def is_player_qualified(player, mode=DEFAULT_PROJECTION_MODE, is_active_season=False):
    apps = int(player.appearances)
    mins = int(player.stats.get("minutes", 0) or 0)
    if mode == PROJECTION_PER90_MINS:
        threshold = 1 if is_active_season else ML_MIN_MINUTES
        return mins >= threshold
    threshold = 1 if is_active_season else MIN_APPEARANCES
    return apps >= threshold


def project_stats(player, mode=DEFAULT_PROJECTION_MODE):
    raw_arr = get_stat_array(player)
    yc = float(player.stats.get("yellow_cards", 0) or 0)
    rc = float(player.stats.get("red_cards", 0) or 0)
    disc_raw = yc + 3.0 * rc

    if mode == PROJECTION_PER90_MINS:
        minutes = float(player.stats.get("minutes", 0) or 0)
        if minutes <= 0:
            proj = {field: 0.0 for field in STAT_FIELDS}
            proj["discipline_penalty"] = 0.0
            return proj
        factor = 90.0 / minutes
        projected = raw_arr * factor
        proj = {field: round(float(val), 2) for field, val in zip(STAT_FIELDS, projected)}
        proj["discipline_penalty"] = round(disc_raw * factor, 2)
        return proj

    apps = float(player.appearances)
    if apps <= 0:
        proj = {field: 0.0 for field in STAT_FIELDS}
        proj["discipline_penalty"] = 0.0
        return proj
    factor = float(TOTAL_MATCHDAYS) / apps
    projected = raw_arr * factor
    proj = {field: round(float(val), 1) for field, val in zip(STAT_FIELDS, projected)}
    proj["discipline_penalty"] = round(disc_raw * factor, 1)
    return proj


def build_projected_rows(players, position="MID", mode=DEFAULT_PROJECTION_MODE, is_active_season=False):
    rows = []
    for player in players or []:
        if position != "All" and player.position != position:
            continue
        if not is_player_qualified(player, mode=mode, is_active_season=is_active_season):
            continue

        projected = project_stats(player, mode=mode)
        rows.append({
            "rank": 0,
            "player_id": player.player_id,
            "name": player.name,
            "team": player.team,
            "position": player.position,
            "appearances": player.appearances,
            "minutes": player.stats["minutes"],
            "proj_goals": projected["goals"],
            "proj_assists": projected["assists"],
            "proj_shots": projected["shots"],
            "proj_tackles": projected["tackles"],
            "proj_clearances": projected["clearances"],
            "proj_clean_sheets": projected["clean_sheets"],
            "proj_saves": projected["saves"],
            "proj_discipline": projected["discipline_penalty"],
        })
    return rows
