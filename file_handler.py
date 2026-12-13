import csv
import json
import os
from models import Player, PLAYER_FIELDS, STAT_FIELDS, TEAM_CODES, POSITIONS

PL_COLUMN_MAP = {
    "Minutes": "minutes",
    "Goals": "goals",
    "Assists": "assists",
    "Shots": "shots",
    "Passes": "passes",
    "Tackles": "tackles",
    "Interceptions": "interceptions",
    "Clearances": "clearances",
    "Clean Sheets": "clean_sheets",
    "Saves": "saves",
    "Yellow Cards": "yellow_cards",
    "Red Cards": "red_cards",
}

POSITION_CORRECTIONS = {
    ("Emerson", "West Ham United"): "DEF",
    ("Josh King", "Fulham"): "MID",
    ("Alex Palmer", "Ipswich Town"): "GKP",
    ("Marco Asensio", "Aston Villa"): "MID",
}

ID_POSITION_CORRECTIONS = {
    "WHU-09": "DEF",
    "FUL-15": "MID",
    "IPS-01": "GKP",
    "AVL-18": "MID",
}


def _parse_non_negative_int(value):
    if value is None:
        return 0
    text = str(value).replace("%", "").strip()
    if text == "":
        return 0
    try:
        return max(0, int(float(text)))
    except (ValueError, TypeError):
        return 0


def import_pl_dataset(pl_csv_path):
    players = []
    skipped = 0
    if not os.path.exists(pl_csv_path):
        return players, skipped

    try:
        with open(pl_csv_path, mode="r", newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            club_counts = {}
            for row in reader:
                try:
                    name = str(row.get("Player Name", "")).strip()
                    team = str(row.get("Club", "")).strip()
                    if team == "Brighton":
                        team = "Brighton & Hove Albion"

                    position = str(row.get("Position", "")).strip()
                    if position == "GK":
                        position = "GKP"
                    position = POSITION_CORRECTIONS.get((name, team), position)

                    appearances = _parse_non_negative_int(row.get("Appearances", 0))

                    if not name or team not in TEAM_CODES or position not in POSITIONS:
                        skipped += 1
                        continue

                    jersey = club_counts.get(team, 0) + 1
                    if jersey > 99:
                        skipped += 1
                        continue
                    club_counts[team] = jersey

                    player_id = f"{TEAM_CODES[team]}-{jersey:02d}"
                    position = ID_POSITION_CORRECTIONS.get(player_id, position)

                    stats = {
                        field: _parse_non_negative_int(row.get(raw_col, 0))
                        for raw_col, field in PL_COLUMN_MAP.items()
                    }

                    players.append(Player(player_id, name, team, jersey, position, appearances, stats))
                except (KeyError, ValueError, TypeError, AttributeError):
                    skipped += 1
    except OSError:
        return [], 0

    return players, skipped


def create_zeroed_copy(players):
    new_season_players = []
    for p in players:
        zero_stats = {field: 0 for field in STAT_FIELDS}
        new_season_players.append(
            Player(p.player_id, p.name, p.team, p.jersey, p.position, appearances=0, stats=zero_stats)
        )
    return new_season_players


def load_players(filepath, seed_pl_path=None):
    players = []
    skipped = 0

    if os.path.exists(filepath):
        try:
            with open(filepath, mode="r", newline="", encoding="utf-8-sig") as file:
                reader = csv.DictReader(file)
                fieldnames = reader.fieldnames or []
                if "player_id" in fieldnames and "minutes" in fieldnames:
                    for row in reader:
                        try:
                            p = Player.from_dict(row)
                            corrected = POSITION_CORRECTIONS.get(
                                (p.name, p.team),
                                ID_POSITION_CORRECTIONS.get(p.player_id, p.position),
                            )
                            p.position = corrected
                            players.append(p)
                        except (KeyError, ValueError, TypeError, AttributeError):
                            skipped += 1
                    return players, skipped
        except OSError:
            pass

    if seed_pl_path and os.path.exists(seed_pl_path):
        players, skipped = import_pl_dataset(seed_pl_path)
        if players:
            save_players(filepath, players)
        return players, skipped

    return players, skipped


def save_players(filepath, players):
    try:
        folder = os.path.dirname(filepath)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(filepath, mode="w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=PLAYER_FIELDS)
            writer.writeheader()
            for player in players:
                writer.writerow(player.to_dict())
        return True
    except OSError:
        return False


def load_json(filepath):
    if not os.path.exists(filepath):
        return None
    try:
        with open(filepath, mode="r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError):
        return None


def save_json(filepath, payload):
    try:
        folder = os.path.dirname(filepath)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(filepath, mode="w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
        return True
    except OSError:
        return False
