import os
import file_handler
import analysis
import validation
from season_manager import SeasonManager
from ml_engine import MLEngine
from models import (
    DEFAULT_PROJECTION_MODE,
    MIN_APPEARANCES,
    ML_MIN_MINUTES,
    Player,
    POSITIONS,
    PROJECTION_MODES,
    PROJECTION_PER90_MINS,
    STAT_FIELDS,
    TEAM_CODES,
)


class PlayerManager:
    def __init__(self, data_dir, seed_pl_file=None):
        self.data_dir = data_dir
        self.seed_pl_file = seed_pl_file
        self.projection_mode = DEFAULT_PROJECTION_MODE
        self.season_manager = SeasonManager(data_dir)
        self.ml_engine = MLEngine(mode=self.projection_mode)

        self.season_players = {}
        self.season_ids = {}
        self.season_name_keys = {}

    def get_projection_mode(self):
        return self.projection_mode

    def set_projection_mode(self, mode):
        if mode not in PROJECTION_MODES:
            raise ValueError(f"Unsupported projection mode: {mode}")
        if mode != self.projection_mode:
            self.projection_mode = mode
            self.retrain_ml()

    def get_qualification_label(self, season=None):
        season = season or self.get_current_season()
        is_active = not self.is_season_locked(season)
        if self.projection_mode == PROJECTION_PER90_MINS:
            return ">= 1 min" if is_active else f">= {ML_MIN_MINUTES} mins"
        return ">= 1 app" if is_active else f">= {MIN_APPEARANCES} apps"

    def get_seasons(self):
        return self.season_manager.get_seasons()

    def get_current_season(self):
        return self.season_manager.get_current_season()

    def set_current_season(self, season):
        self.season_manager.set_current_season(season)

    def get_season_status(self, season=None):
        season = season or self.get_current_season()
        return self.season_manager.get_status(season)

    def is_season_locked(self, season=None):
        season = season or self.get_current_season()
        return self.season_manager.is_completed(season)

    def _store_season_players(self, season, loaded_players):
        players = []
        player_ids = set()
        name_keys = set()
        skipped = 0

        for player in loaded_players:
            expected_id = self.make_player_id(player.team, player.jersey)
            name_key = (player.name.lower(), player.team)
            if (
                player.player_id != expected_id
                or player.player_id in player_ids
                or name_key in name_keys
            ):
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
        self.season_manager.load_meta()
        self.season_players.clear()
        self.season_ids.clear()
        self.season_name_keys.clear()

        total_skipped = 0
        seasons = self.get_seasons()

        path_24 = self.season_manager.get_csv_path("2024-25")
        loaded_24, skipped_24 = file_handler.load_players(path_24, self.seed_pl_file)
        total_skipped += skipped_24 + self._store_season_players("2024-25", loaded_24)

        for season in seasons:
            if season == "2024-25":
                continue
            csv_path = self.season_manager.get_csv_path(season)
            if os.path.exists(csv_path):
                loaded, skipped = file_handler.load_players(csv_path)
            else:
                base_roster = self.season_players.get("2024-25", [])
                loaded = file_handler.create_zeroed_copy(base_roster)
                skipped = 0
                if loaded:
                    file_handler.save_players(csv_path, loaded)
            total_skipped += skipped + self._store_season_players(season, loaded)

        self.retrain_ml()
        return f"Loaded {len(seasons)} season(s). Skipped {total_skipped} bad row(s)."

    def get_training_players(self):
        completed = self.season_manager.get_completed_seasons()
        corpus = []
        for s_name in completed:
            corpus.extend(self.season_players.get(s_name, []))
        if not corpus:
            for s_name in self.get_seasons():
                corpus.extend(self.season_players.get(s_name, []))
        return corpus

    def retrain_ml(self):
        corpus = self.get_training_players()
        self.ml_engine.fit(corpus, mode=self.projection_mode)

    def save_season(self, season=None):
        season = season or self.get_current_season()
        return file_handler.save_players(
            self.season_manager.get_csv_path(season),
            self.season_players.get(season, []),
        )

    def save_all(self):
        ok_all = self.season_manager.save_meta()
        for season in self.get_seasons():
            if not self.save_season(season):
                ok_all = False
        return ok_all

    def create_new_season(self, season_name=None):
        existing = self.get_seasons()
        if not season_name or str(season_name).strip() == "":
            season_name = self.season_manager.suggest_next_season()
        season_name = validation.validate_season_name(season_name, existing)

        source_season = existing[-1] if existing else "2024-25"
        cloned = file_handler.create_zeroed_copy(self.season_players.get(source_season, []))

        csv_path = self.season_manager.add_season(season_name)
        self._store_season_players(season_name, cloned)
        file_handler.save_players(csv_path, self.season_players[season_name])
        return season_name

    def mark_season_complete(self, season=None):
        season = season or self.get_current_season()
        if self.is_season_locked(season):
            raise ValueError(f"Season {season} is already marked as completed.")
        self.season_manager.mark_completed(season)
        self.save_season(season)
        self.retrain_ml()
        return season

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

    def create_player(
        self,
        name,
        team,
        jersey_text,
        position,
        season=None,
        include_initial_stats=False,
        appearances_text="0",
        stat_texts=None,
    ):
        season = season or self.get_current_season()
        if self.is_season_locked(season):
            raise ValueError(
                f"Season {season} is completed and locked. Switch to an Active season to create players."
            )

        name = validation.validate_name(name)
        team = validation.validate_choice(team, TEAM_CODES, "team")
        jersey = validation.validate_jersey(jersey_text)
        position = validation.validate_choice(position, POSITIONS, "position")
        player_id = self.make_player_id(team, jersey)
        validation.validate_no_duplicate(
            player_id, name, team, self.season_ids[season], self.season_name_keys[season]
        )

        if include_initial_stats:
            apps, stats = validation.validate_initial_stats(appearances_text, stat_texts)
            new_player = Player(player_id, name, team, jersey, position, appearances=apps, stats=stats)
        else:
            new_player = Player(player_id, name, team, jersey, position)

        self.season_players[season].append(new_player)
        self.season_ids[season].add(player_id)
        self.season_name_keys[season].add((name.lower(), team))
        self.save_season(season)
        return new_player

    def find_player(self, player_id, season=None):
        season = season or self.get_current_season()
        for player in self.season_players.get(season, []):
            if player.player_id == player_id:
                return player
        return None

    def delete_player(self, player_id, season=None):
        season = season or self.get_current_season()
        player_id = validation.validate_existing_player_id(player_id, self.season_ids[season])
        player = self.find_player(player_id, season)
        if player is not None:
            self.season_players[season].remove(player)
            self.season_name_keys[season].discard((player.name.lower(), player.team))
        self.season_ids[season].discard(player_id)
        self.save_season(season)
        if self.is_season_locked(season):
            self.retrain_ml()

    def search_players(self, keyword, position="All", season=None):
        season = season or self.get_current_season()
        kw = str(keyword).strip().lower()
        results = []
        for player in self.season_players.get(season, []):
            if position != "All" and player.position != position:
                continue
            if (
                kw == ""
                or kw in player.player_id.lower()
                or kw in player.name.lower()
                or kw in player.team.lower()
            ):
                results.append(player)
        return results

    def add_matchday_stats(self, player_id, stat_texts, season=None):
        season = season or self.get_current_season()
        if self.is_season_locked(season):
            raise ValueError(
                f"Season {season} is completed and locked. Select an Active season to add match day stats."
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

    def get_all_players(self, season=None):
        season = season or self.get_current_season()
        return self.season_players.get(season, [])

    def get_team_names(self):
        return sorted(TEAM_CODES)

    def get_player_labels(self, season=None):
        season = season or self.get_current_season()
        labels = [f"{p.player_id} | {p.name}" for p in self.season_players.get(season, [])]
        return sorted(labels)

    def get_leaderboard(self, position="MID", season=None):
        season = season or self.get_current_season()
        is_active = not self.is_season_locked(season)
        base_rows = analysis.build_projected_rows(
            self.get_all_players(season),
            position=position,
            mode=self.projection_mode,
            is_active_season=is_active,
        )
        if not base_rows:
            return []

        player_map = {p.player_id: p for p in self.get_all_players(season)}
        ml_info_map = self.ml_engine.score_players([player_map[r["player_id"]] for r in base_rows])

        for r in base_rows:
            info = ml_info_map.get(r["player_id"], {})
            r["tier_id"] = info.get("tier_id", 0)
            r["ml_tier"] = info.get("tier_label", "Developing")
            r["ml_confidence"] = info.get("confidence", 0.0)
            r["ml_score"] = info.get("ml_score", 0.0)
            r["ml_score_raw"] = info.get("ml_score_raw", -1e9)

        base_rows.sort(
            key=lambda r: (-r["tier_id"], -r["ml_score_raw"], -r["ml_confidence"], r["name"].lower())
        )

        for idx, row in enumerate(base_rows, start=1):
            row["rank"] = idx
        return base_rows

    def get_similar_players(self, player_id, season=None, top_n=3):
        season = season or self.get_current_season()
        player = self.find_player(player_id, season=season)
        if player is None:
            return []
        return self.ml_engine.find_similar_players(player, top_n=top_n)
