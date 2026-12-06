import os
import file_handler
import analysis
import validation
from models import Player, STAT_FIELDS, POSITIONS, TEAM_CODES, SEASONS, LOCKED_SEASONS, MIN_MINUTES


class PlayerManager:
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

    def is_season_locked(self, season):
        return season in LOCKED_SEASONS

    def get_min_minutes(self, season):
        return MIN_MINUTES if season == "2024-25" else 1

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

    def load_all(self):
        loaded_24, skipped_24 = file_handler.load_players(self.season_files["2024-25"], self.seed_pl_file)
        skipped_24 += self._store_season_players("2024-25", loaded_24)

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

    def save_season(self, season):
        return file_handler.save_players(self.season_files[season], self.season_players[season])

    def save_all(self):
        ok_all = True
        for season in SEASONS:
            if not self.save_season(season):
                ok_all = False
        return ok_all

    def make_player_id(self, team, jersey):
        return f"{TEAM_CODES[team]}-{jersey:02d}"

    def preview_player_id(self, team, jersey_text):
        if team not in TEAM_CODES:
            return ""
        try:
            jersey = validation.validate_jersey(jersey_text)
            return self.make_player_id(team, jersey)
        except ValueError:
            return ""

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

    def find_player(self, player_id, season="2024-25"):
        for player in self.season_players[season]:
            if player.player_id == player_id:
                return player
        return None

    def delete_player(self, player_id, season="2024-25"):
        player_id = validation.validate_existing_player_id(player_id, self.season_ids[season])
        player = self.find_player(player_id, season)
        if player is not None:
            self.season_players[season].remove(player)
            self.season_name_keys[season].discard((player.name.lower(), player.team))
        self.season_ids[season].discard(player_id)
        self.save_season(season)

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

    def get_all_players(self, season="2024-25"):
        return self.season_players[season]

    def get_team_names(self):
        return sorted(TEAM_CODES)

    def get_player_labels(self, season="2024-25"):
        labels = [f"{p.player_id} | {p.name}" for p in self.season_players[season]]
        return sorted(labels)

    def get_leaderboard(self, position="All", season="2024-25"):
        min_mins = self.get_min_minutes(season)
        return analysis.build_leaderboard(self.season_players[season], position, min_minutes=min_mins)

    def get_dataframe(self, season="2024-25"):
        return file_handler.players_to_dataframe(self.season_players[season])
