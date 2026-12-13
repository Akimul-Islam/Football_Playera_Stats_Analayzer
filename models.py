SEASONS = ("2024-25", "2025-26")
LOCKED_SEASONS = ("2024-25",)

POSITIONS = ("GKP", "DEF", "MID", "FWD")

TIER_NAMES = {
    0: "Developing",
    1: "Solid",
    2: "Elite",
}

PROJECTION_38_APPS = "38-Match (Apps >= 3)"
PROJECTION_PER90_MINS = "Per-90 (Min >= 450)"
PROJECTION_MODES = (PROJECTION_38_APPS, PROJECTION_PER90_MINS)
DEFAULT_PROJECTION_MODE = PROJECTION_38_APPS

STAT_FIELDS = (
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
    "yellow_cards",
    "red_cards",
)

PLAYER_FIELDS = ("player_id", "name", "team", "jersey", "position", "appearances") + STAT_FIELDS

TOTAL_MATCHDAYS = 38
SEASON_MINUTES = TOTAL_MATCHDAYS * 90
MIN_APPEARANCES = 3
ML_MIN_MINUTES = 450
MAX_JERSEY = 99

TEAM_CODES = {
    "Arsenal": "ARS",
    "Aston Villa": "AVL",
    "Bournemouth": "BOU",
    "Brentford": "BRE",
    "Brighton & Hove Albion": "BHA",
    "Chelsea": "CHE",
    "Crystal Palace": "CRY",
    "Everton": "EVE",
    "Fulham": "FUL",
    "Ipswich Town": "IPS",
    "Leicester City": "LEI",
    "Liverpool": "LIV",
    "Manchester City": "MCI",
    "Manchester United": "MUN",
    "Newcastle United": "NEW",
    "Nottingham Forest": "NFO",
    "Southampton": "SOU",
    "Tottenham Hotspur": "TOT",
    "West Ham United": "WHU",
    "Wolverhampton Wanderers": "WOL",
}

MAX_PER_MATCHDAY = {
    "minutes": 120,
    "goals": 10,
    "assists": 10,
    "shots": 20,
    "passes": 150,
    "tackles": 20,
    "interceptions": 20,
    "clearances": 30,
    "clean_sheets": 1,
    "saves": 20,
    "yellow_cards": 2,
    "red_cards": 1,
}


class Player:
    def __init__(self, player_id, name, team, jersey, position, appearances=0, stats=None):
        self.player_id = player_id
        self.name = name
        self.team = team
        self.jersey = jersey
        self.position = position
        self.appearances = appearances
        if stats is None:
            stats = {field: 0 for field in STAT_FIELDS}
        self.stats = stats

    def add_matchday(self, new_stats):
        for field in STAT_FIELDS:
            self.stats[field] += new_stats[field]
        self.appearances += 1

    def to_dict(self):
        data = {
            "player_id": self.player_id,
            "name": self.name,
            "team": self.team,
            "jersey": self.jersey,
            "position": self.position,
            "appearances": self.appearances,
        }
        data.update(self.stats)
        return data

    @staticmethod
    def from_dict(data):
        player_id = str(data["player_id"]).strip()
        name = str(data["name"]).strip()
        team = str(data["team"]).strip()
        if team == "Brighton":
            team = "Brighton & Hove Albion"

        position = str(data["position"]).strip()
        if position == "GK":
            position = "GKP"

        jersey = int(data["jersey"])
        appearances = int(data["appearances"])

        if not player_id or not name:
            raise ValueError("Missing player_id or name in CSV row")
        if team not in TEAM_CODES:
            raise ValueError(f"Unknown team in CSV row: {team}")
        if position not in POSITIONS:
            raise ValueError(f"Invalid position in CSV row: {position}")
        if jersey < 1 or jersey > MAX_JERSEY:
            raise ValueError("Invalid jersey number in CSV row")
        if appearances < 0 or appearances > TOTAL_MATCHDAYS:
            raise ValueError("Invalid appearances count in CSV row")

        stats = {}
        for field in STAT_FIELDS:
            value = int(float(data[field]))
            if value < 0:
                raise ValueError(f"Negative stat ({field}) in CSV row")
            stats[field] = value

        return Player(player_id, name, team, jersey, position, appearances, stats)
