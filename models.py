# models.py - Constants and Player data class for the Premier League Analyzer

SEASONS = ("2024-25", "2025-26")
LOCKED_SEASONS = ("2024-25",)           # Stats cannot be edited in 2024-25 (deleting is allowed)

POSITIONS = ("GKP", "DEF", "MID", "FWD")

# Core cumulative stats tracked for every player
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
SEASON_MINUTES = TOTAL_MATCHDAYS * 90   # 3420 minutes in a full 38-match season
MIN_MINUTES = 270                       # Minimum minutes for 2024-25 leaderboard and KNN
MAX_JERSEY = 99

# All 20 Premier League clubs and their 3-letter ID codes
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

# Maximum realistic value allowed for a single match day entry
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

# Position-specific stat weights used for weighted performance scoring
WEIGHTS = {
    "FWD": {"goals": 5, "assists": 4, "shots": 0.5, "yellow_cards": -1, "red_cards": -3},
    "MID": {"goals": 4, "assists": 5, "passes": 0.05, "tackles": 2, "interceptions": 2, "yellow_cards": -1, "red_cards": -3},
    "DEF": {"goals": 4, "assists": 3, "clean_sheets": 5, "tackles": 3, "interceptions": 3, "clearances": 0.5, "yellow_cards": -1, "red_cards": -3},
    "GKP": {"clean_sheets": 5, "saves": 1, "yellow_cards": -1, "red_cards": -3},
}


class Player:
    """Stores one Premier League player and their cumulative season statistics."""

    # Initialize a Player object with default 0 stats if none are provided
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

    # Add one match day's stats to the player's season totals
    def add_matchday(self, new_stats):
        for field in STAT_FIELDS:
            self.stats[field] += new_stats[field]
        self.appearances += 1

    # Convert the Player object to a flat dictionary for saving to CSV or Pandas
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

    # Create a Player object from a dictionary row, validating required fields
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
