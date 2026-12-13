import os
import file_handler


class SeasonManager:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.meta_path = os.path.join(data_dir, "seasons_meta.json")
        self.current_season = "2024-25"
        self.seasons = {}

    @staticmethod
    def season_to_filename(season_name):
        parts = season_name.strip().split("-")
        if len(parts) == 2 and len(parts[0]) == 4:
            return f"players_{parts[0][2:]}_{parts[1]}.csv"
        safe = season_name.strip().replace("-", "_")
        return f"players_{safe}.csv"

    def _default_meta(self):
        return {
            "current_season": "2024-25",
            "seasons": {
                "2024-25": {
                    "status": "completed",
                    "csv_file": "players_24_25.csv",
                },
                "2025-26": {
                    "status": "active",
                    "csv_file": "players_25_26.csv",
                },
            },
        }

    def load_meta(self):
        raw = file_handler.load_json(self.meta_path)
        if not isinstance(raw, dict) or not isinstance(raw.get("seasons"), dict) or not raw["seasons"]:
            raw = self._default_meta()
            self.seasons = raw["seasons"]
            self.current_season = raw["current_season"]
            self.save_meta()
            return

        cleaned = {}
        for s_name, info in raw["seasons"].items():
            if not isinstance(info, dict):
                continue
            status = str(info.get("status", "active")).lower()
            if status not in ("completed", "active"):
                status = "active"
            csv_file = str(info.get("csv_file") or self.season_to_filename(s_name))
            cleaned[str(s_name)] = {"status": status, "csv_file": csv_file}

        if "2024-25" not in cleaned:
            cleaned["2024-25"] = {"status": "completed", "csv_file": "players_24_25.csv"}
        if "2025-26" not in cleaned:
            cleaned["2025-26"] = {"status": "active", "csv_file": "players_25_26.csv"}

        self.seasons = dict(sorted(cleaned.items(), key=lambda kv: kv[0]))
        cur = str(raw.get("current_season", "2024-25"))
        self.current_season = cur if cur in self.seasons else self.get_seasons()[0]
        self.save_meta()

    def save_meta(self):
        payload = {
            "current_season": self.current_season,
            "seasons": self.seasons,
        }
        return file_handler.save_json(self.meta_path, payload)

    def get_seasons(self):
        return sorted(self.seasons.keys())

    def get_current_season(self):
        return self.current_season

    def set_current_season(self, season):
        if season not in self.seasons:
            raise ValueError(f"Unknown season: {season}")
        self.current_season = season
        self.save_meta()

    def get_status(self, season):
        info = self.seasons.get(season)
        return info["status"] if info else "active"

    def is_completed(self, season):
        return self.get_status(season) == "completed"

    def is_active(self, season):
        return self.get_status(season) == "active"

    def get_completed_seasons(self):
        return [s for s in self.get_seasons() if self.is_completed(s)]

    def get_active_seasons(self):
        return [s for s in self.get_seasons() if self.is_active(s)]

    def get_csv_path(self, season):
        info = self.seasons.get(season)
        csv_file = info["csv_file"] if info else self.season_to_filename(season)
        return os.path.join(self.data_dir, csv_file)

    def suggest_next_season(self):
        ordered = self.get_seasons()
        if not ordered:
            return "2025-26"
        latest = ordered[-1]
        try:
            start_year = int(latest.split("-")[0]) + 1
            return f"{start_year}-{(start_year + 1) % 100:02d}"
        except (ValueError, IndexError):
            return "2026-27"

    def add_season(self, season_name):
        csv_file = self.season_to_filename(season_name)
        self.seasons[season_name] = {
            "status": "active",
            "csv_file": csv_file,
        }
        self.seasons = dict(sorted(self.seasons.items(), key=lambda kv: kv[0]))
        self.current_season = season_name
        self.save_meta()
        return os.path.join(self.data_dir, csv_file)

    def mark_completed(self, season_name):
        if season_name not in self.seasons:
            raise ValueError(f"Unknown season: {season_name}")
        self.seasons[season_name]["status"] = "completed"
        self.save_meta()
