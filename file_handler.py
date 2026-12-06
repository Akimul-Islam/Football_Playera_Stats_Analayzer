import os
import pandas as pd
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


def clean_pl_dataframe(df):
    df = df.copy()

    for col in df.columns:
        if "%" in col:
            df[col] = df[col].astype(str).str.replace("%", "", regex=False).str.strip()
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    if "Club" in df.columns:
        df["Club"] = df["Club"].astype(str).str.strip().replace({"Brighton": "Brighton & Hove Albion"})
    if "Position" in df.columns:
        df["Position"] = df["Position"].astype(str).str.strip().replace({"GK": "GKP"})

    return df


def import_pl_dataset(pl_csv_path):
    players = []
    skipped = 0
    if not os.path.exists(pl_csv_path):
        return players, skipped

    try:
        df = pd.read_csv(pl_csv_path, encoding="utf-8-sig")
    except OSError:
        return players, skipped

    df = clean_pl_dataframe(df)

    club_counts = {}
    for _, row in df.iterrows():
        try:
            name = str(row["Player Name"]).strip()
            team = str(row["Club"]).strip()
            position = str(row["Position"]).strip()
            appearances = int(pd.to_numeric(row["Appearances"], errors="coerce") or 0)

            if not name or team not in TEAM_CODES or position not in POSITIONS:
                skipped += 1
                continue

            jersey = club_counts.get(team, 0) + 1
            if jersey > 99:
                skipped += 1
                continue
            club_counts[team] = jersey

            player_id = f"{TEAM_CODES[team]}-{jersey:02d}"

            stats = {}
            for raw_col, field in PL_COLUMN_MAP.items():
                val = pd.to_numeric(row.get(raw_col, 0), errors="coerce")
                stats[field] = max(0, int(0 if pd.isna(val) else val))

            players.append(Player(player_id, name, team, jersey, position, appearances, stats))
        except (KeyError, ValueError, TypeError):
            skipped += 1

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
            df = pd.read_csv(filepath, encoding="utf-8-sig")
            if "player_id" in df.columns and "minutes" in df.columns:
                for _, row in df.iterrows():
                    try:
                        players.append(Player.from_dict(row.to_dict()))
                    except (KeyError, ValueError, TypeError, AttributeError):
                        skipped += 1
                return players, skipped
        except (OSError, pd.errors.EmptyDataError):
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
        rows = [player.to_dict() for player in players]
        df = pd.DataFrame(rows, columns=PLAYER_FIELDS)
        df.to_csv(filepath, index=False, encoding="utf-8")
        return True
    except OSError:
        return False


def players_to_dataframe(players):
    if not players:
        return pd.DataFrame(columns=PLAYER_FIELDS)

    df = pd.DataFrame([p.to_dict() for p in players])

    ninety_count = df["minutes"].replace(0, pd.NA) / 90.0
    for field in STAT_FIELDS:
        if field != "minutes":
            df[f"{field}_per90"] = (df[field] / ninety_count).fillna(0.0).round(2)

    return df
