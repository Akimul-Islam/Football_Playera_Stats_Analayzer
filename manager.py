# manager.py - PlayerManager coordinating 2024-25 (locked stats) and 2025-26 (editable) seasons

import os
import file_handler
import analysis
import validation
from models import Player, STAT_FIELDS, POSITIONS, TEAM_CODES, SEASONS, LOCKED_SEASONS, MIN_MINUTES


class PlayerManager:
    """Manages player records, CSV files, leaderboards, and DataFrames across seasons."""

    # Initialize CSV file paths and per-season player collections
    def __init__(self, data_dir, seed_pl_file=None):
        self.data_dir = data_dir
        self.seed_pl_file = seed_pl_file

        self.season_files = {
            "2024-25": os.path.join(data_dir, "players_24_25.csv"),
            "2025-26": os.path.join(data_dir, "players_25_26.csv"),
        }

        self.season_players = {season: [] for season in SEASONS}
        self.season_ids = {season: set() for season in SEASONS}
        self.season_name_keys = {season: set() for season in SEASONS}

    # Check whether a season's stats/creation are locked (2024-25 is locked)
    def is_season_locked(self, season):
        return season in LOCKED_SEASONS

    # Return the minimum minutes threshold (270 for full 2024-25 season, 1 for new 2025-26 season)
    def get_min_minutes(self, season):
        return MIN_MINUTES if season == "2024-25" else 1

    # Store a loaded player list into a season while filtering out duplicate IDs/names
    def _store_season_players(self, season, loaded_players):
        players = []
        player_ids = set()
        name_keys = set()
        skipped = 0

        for player in loaded_players:
            expected_id = self.make_player_id(player.team, player.jersey)
            name_key = (player.name.lower(), player.team)
            if (player.player_id != expected_id or
                    player.player_id in player_ids or
                    name_key in name_keys):
                skipped += 1
            else:
                players.append(player)
                player_ids.add(player.player_id)
                name_keys.add(name_key)

        self.season_players[season] = players
        self.season_ids[season] = player_ids
        self.season_name_keys[season] = name_keys
        return skipped

    # Load both 2024-25 and 2025-26 CSVs (auto-creating them if they don't exist yet)
    def load_all(self):
        # 1. Load 2024-25 (auto-import from data/pl_dataset.csv if players_24_25.csv is missing)
        loaded_24, skipped_24 = file_handler.load_players(self.season_files["2024-25"], self.seed_pl_file)
        skipped_24 += self._store_season_players("2024-25", loaded_24)

        # 2. Load 2025-26 (if missing, copy players from 2024-25 with all stats set to 0)
        file_25 = self.season_files["2025-26"]
        if os.path.exists(file_25):
            loaded_25, skipped_25 = file_handler.load_players(file_25)
        else:
            loaded_25 = file_handler.create_zeroed_copy(self.season_players["2024-25"])
            skipped_25 = 0
            if loaded_25:
                file_handler.save_players(file_25, loaded_25)

        skipped_25 += self._store_season_players("2025-26", loaded_25)

        count_24 = len(self.season_players["2024-25"])
        count_25 = len(self.season_players["2025-26"])
        return f"Loaded 2024-25 ({count_24} players) and 2025-26 ({count_25} players). Skipped {skipped_24 + skipped_25} bad rows."

    # Save a single season's players to its CSV file
    def save_season(self, season):
        return file_handler.save_players(self.season_files[season], self.season_players[season])

    # Save all seasons to their respective CSV files
    def save_all(self):
        ok_all = True
        for season in SEASONS:
            if not self.save_season(season):
                ok_all = False
        return ok_all

    # Build a player ID from team code and 2-digit jersey number (e.g. ARS-07)
    def make_player_id(self, team, jersey):
        return f"{TEAM_CODES[team]}-{jersey:02d}"

    # Preview the auto-generated player ID live in the Players tab
    def preview_player_id(self, team, jersey_text):
        if team not in TEAM_CODES:
            return ""
        try:
            jersey = validation.validate_jersey(jersey_text)
            return self.make_player_id(team, jersey)
        except ValueError:
            return ""

    # Create a new player in the selected season (blocked in locked 2024-25 season)
    def create_player(self, name, team, jersey_text, position, season="2025-26"):
        if self.is_season_locked(season):
            raise ValueError(f"Season {season} is locked. Switch to 2025-26 to create new players.")

        name = validation.validate_name(name)
        team = validation.validate_choice(team, TEAM_CODES, "team")
        jersey = validation.validate_jersey(jersey_text)
        position = validation.validate_choice(position, POSITIONS, "position")
        player_id = self.make_player_id(team, jersey)
        validation.validate_no_duplicate(
            player_id, name, team, self.season_ids[season], self.season_name_keys[season]
        )

        new_player = Player(player_id, name, team, jersey, position)
        self.season_players[season].append(new_player)
        self.season_ids[season].add(player_id)
        self.season_name_keys[season].add((name.lower(), team))
        self.save_season(season)
        return new_player

    # Find a player by ID inside the given season, or return None
    def find_player(self, player_id, season="2024-25"):
        for player in self.season_players[season]:
            if player.player_id == player_id:
                return player
        return None

    # Delete a player by ID from the given season (allowed in both 2024-25 and 2025-26)
    def delete_player(self, player_id, season="2024-25"):
        player_id = validation.validate_existing_player_id(player_id, self.season_ids[season])
        player = self.find_player(player_id, season)
        if player is not None:
            self.season_players[season].remove(player)
            self.season_name_keys[season].discard((player.name.lower(), player.team))
        self.season_ids[season].discard(player_id)
        self.save_season(season)

    # Search players in a given season by keyword (ID, name, or team) and optional position filter
    def search_players(self, keyword, position="All", season="2024-25"):
        kw = keyword.strip().lower()
        results = []
        for player in self.season_players[season]:
            if position != "All" and player.position != position:
                continue
            if (kw == "" or
                    kw in player.player_id.lower() or
                    kw in player.name.lower() or
                    kw in player.team.lower()):
                results.append(player)
        return results

    # Add one match day's stats to a player (only allowed in unlocked seasons like 2025-26)
    def add_matchday_stats(self, player_id, stat_texts, season="2025-26"):
        if self.is_season_locked(season):
            raise ValueError(
                f"Season {season} stats are locked and cannot be changed. Select 2025-26 to add match day stats."
            )

        player_id = validation.validate_existing_player_id(player_id, self.season_ids[season])
        player = self.find_player(player_id, season)
        validation.validate_appearance_limit(player.appearances)
        new_stats = {}
        for field in STAT_FIELDS:
            new_stats[field] = validation.validate_stat(stat_texts[field], field)
        player.add_matchday(new_stats)
        self.save_season(season)
        return player

    # Return all players for a specific season
    def get_all_players(self, season="2024-25"):
        return self.season_players[season]

    # Return a sorted list of all 20 Premier League club names
    def get_team_names(self):
        return sorted(TEAM_CODES)

    # Return sorted "ID | Name" labels for a specific season
    def get_player_labels(self, season="2024-25"):
        labels = [f"{p.player_id} | {p.name}" for p in self.season_players[season]]
        return sorted(labels)

    # Return ranked leaderboard rows for a season and position filter
    def get_leaderboard(self, position="All", season="2024-25"):
        min_mins = self.get_min_minutes(season)
        return analysis.build_leaderboard(self.season_players[season], position, min_minutes=min_mins)

    # Return a Pandas DataFrame (with per-90 columns) for a specific season
    def get_dataframe(self, season="2024-25"):
        return file_handler.players_to_dataframe(self.season_players[season])
