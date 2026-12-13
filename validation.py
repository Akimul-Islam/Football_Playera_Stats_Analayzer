import re
from models import MAX_JERSEY, TOTAL_MATCHDAYS, MAX_PER_MATCHDAY, STAT_FIELDS


def validate_not_empty(text, field_name):
    text = str(text).strip()
    if text == "":
        raise ValueError(f"{field_name} cannot be empty")
    return text


def validate_name(text):
    name = validate_not_empty(text, "Name")
    if len(name) > 40:
        raise ValueError("Name cannot be longer than 40 characters")
    has_letter = False
    for ch in name:
        if ch.isalpha():
            has_letter = True
        elif ch not in (" ", ".", "'", "-"):
            raise ValueError("Name can only contain letters, spaces, hyphens, apostrophes, or periods")
    if not has_letter:
        raise ValueError("Name must contain at least one letter")
    return name


def validate_jersey(text):
    text = str(text).strip()
    try:
        number = int(text)
    except ValueError:
        raise ValueError("Jersey must be a whole number")
    if number < 1 or number > MAX_JERSEY:
        raise ValueError(f"Jersey must be between 1 and {MAX_JERSEY}")
    return number


def validate_choice(text, options, field_name):
    text = str(text).strip()
    if text not in options:
        raise ValueError(f"Please choose a {field_name}")
    return text


def validate_no_duplicate(player_id, name, team, existing_ids, existing_keys):
    if player_id in existing_ids:
        raise ValueError(f"That jersey number is already used in this team (ID {player_id})")
    if (name.lower(), team) in existing_keys:
        raise ValueError("This player already exists in this team")


def validate_existing_player_id(player_id, existing_ids):
    player_id = str(player_id).strip()
    if player_id not in existing_ids:
        raise ValueError("Player not found")
    return player_id


def validate_appearance_limit(appearances):
    if appearances >= TOTAL_MATCHDAYS:
        raise ValueError(f"This player already has {TOTAL_MATCHDAYS} appearances")


def validate_stat(text, field_name):
    text = str(text).strip()
    try:
        number = int(text)
    except ValueError:
        raise ValueError(f"{field_name} must be a whole number")
    if number < 0:
        raise ValueError(f"{field_name} cannot be negative")
    limit = MAX_PER_MATCHDAY[field_name]
    if number > limit:
        raise ValueError(f"{field_name} cannot be more than {limit} in one match day")
    return number


def validate_initial_stats(appearances_text, stat_texts):
    try:
        apps = int(str(appearances_text).strip())
    except ValueError:
        raise ValueError("Initial appearances must be a whole number")
    if apps < 1 or apps > TOTAL_MATCHDAYS:
        raise ValueError(f"Initial appearances must be between 1 and {TOTAL_MATCHDAYS}")

    validated = {}
    stat_texts = stat_texts or {}
    for field in STAT_FIELDS:
        raw = str(stat_texts.get(field, "0")).strip()
        try:
            val = int(raw)
        except ValueError:
            raise ValueError(f"{field} must be a whole number")
        if val < 0:
            raise ValueError(f"{field} cannot be negative")
        max_allowed = apps * MAX_PER_MATCHDAY[field]
        if val > max_allowed:
            raise ValueError(f"{field} cannot exceed {max_allowed} across {apps} appearance(s)")
        validated[field] = val

    if validated["minutes"] < 1:
        raise ValueError("Minutes must be at least 1 when initial appearances are recorded")
    return apps, validated


def validate_season_name(text, existing_seasons):
    season = str(text).strip()
    match = re.fullmatch(r"(\d{4})-(\d{2})", season)
    if not match:
        raise ValueError("Season must use YYYY-YY format (for example, 2026-27)")
    start_year = int(match.group(1))
    end_two = int(match.group(2))
    if (start_year + 1) % 100 != end_two:
        raise ValueError(f"End year must follow {start_year} (expected {start_year}-{(start_year + 1) % 100:02d})")
    if season in existing_seasons:
        raise ValueError(f"Season {season} already exists")
    return season
