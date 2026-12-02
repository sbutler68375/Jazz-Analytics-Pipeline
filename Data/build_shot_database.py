"""
Goal: Build a cleaned SQLite database from the NBA shot files.

Reads the 2022-23, 2023-24, and 2024-25 season files in Data/Raw/, standardizes
column names and types, reports missing values and repeated shots, and
replaces the shots table in Data/Cleaned/jazz_shots.sqlite.

Running the script again rebuilds that table from the raw files, so shots
are not added a second time. The files in Data/Raw/ are not modified.
Run it from the project folder with: python Data/build_shot_database.py
"""

from pathlib import Path

import pandas as pd
import sqlite3

DATA_DIR = Path(__file__).resolve().parent / "Raw"
DB_PATH = Path(__file__).resolve().parent / "Cleaned" / "jazz_shots.sqlite"

SEASON_FILES = [
    "NBA_2023_Shots.csv",  # 2022-23
    "NBA_2024_Shots.csv",  # 2023-24
    "NBA_2025_Shots.csv",  # 2024-25
]

# Position is missing from the 2024-25 file, so it is left out of every season.
COLUMNS_TO_DROP = ["position_group", "position"]

COLUMNS = [
    "season_1",
    "season_2",
    "team_id",
    "team_name",
    "player_id",
    "player_name",
    "game_date",
    "game_id",
    "home_team",
    "away_team",
    "event_type",
    "shot_made",
    "action_type",
    "shot_type",
    "basic_zone",
    "zone_name",
    "zone_abb",
    "zone_range",
    "loc_x",
    "loc_y",
    "shot_distance",
    "quarter",
    "mins_left",
    "secs_left",
]

INTEGER_COLUMNS = [
    "season_1",
    "team_id",
    "player_id",
    "game_id",
    "shot_distance",
    "quarter",
    "mins_left",
    "secs_left",
]

TEXT_COLUMNS = [
    "season_2",
    "team_name",
    "player_name",
    "home_team",
    "away_team",
    "event_type",
    "action_type",
    "shot_type",
    "basic_zone",
    "zone_name",
    "zone_abb",
    "zone_range",
]

# Several real shots can share one clock second (a miss and a putback tip).
# shot_number separates those rows. Together these fields identify one shot.
SHOT_KEY = ["game_id", "player_id", "quarter", "mins_left", "secs_left"]


def load_season(path: Path) -> pd.DataFrame:
    """Read one raw season file and return it with the shared column layout."""
    shots = pd.read_csv(path)
    shots.columns = shots.columns.str.strip().str.lower()
    shots = shots.drop(columns=[c for c in COLUMNS_TO_DROP if c in shots.columns])

    missing = [column for column in COLUMNS if column not in shots.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")

    return shots[COLUMNS].copy()


def standardize_types(shots: pd.DataFrame) -> pd.DataFrame:
    """Force one set of types so all three seasons can be stacked."""
    shots = shots.copy()

    for column in TEXT_COLUMNS:
        shots[column] = shots[column].astype("string").str.strip()
        shots.loc[shots[column] == "", column] = pd.NA

    for column in INTEGER_COLUMNS:
        shots[column] = pd.to_numeric(shots[column], errors="coerce").astype("Int64")

    shots["loc_x"] = pd.to_numeric(shots["loc_x"], errors="coerce")
    shots["loc_y"] = pd.to_numeric(shots["loc_y"], errors="coerce")
    shots["game_date"] = pd.to_datetime(
        shots["game_date"], format="%m-%d-%Y", errors="coerce"
    )

    if shots["shot_made"].dtype == bool:
        made = shots["shot_made"]
    else:
        made = (
            shots["shot_made"]
            .astype("string")
            .str.strip()
            .str.lower()
            .map({"true": True, "false": False, "1": True, "0": False})
        )
    shots["shot_made"] = made.astype("boolean")

    return shots


def report_missing(shots: pd.DataFrame) -> pd.Series:
    """Print how many values are missing in each column."""
    missing = shots.isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("Missing values: none")
    else:
        print("Missing values:")
        for column, count in missing.items():
            print(f"  {column}: {count}")
    return missing


def drop_unusable_rows(shots: pd.DataFrame) -> pd.DataFrame:
    """Remove rows that have no shot result or no clock identity."""
    required = SHOT_KEY + ["shot_made"]
    unusable = shots[required].isna().any(axis=1)
    print(f"Rows missing a shot result or clock identity: {int(unusable.sum())}")
    return shots.loc[~unusable].copy()


def drop_exact_duplicates(shots: pd.DataFrame) -> pd.DataFrame:
    """Remove copied rows and report how many were removed."""
    exact = shots.duplicated(keep="first")
    print(f"Exact duplicate rows removed: {int(exact.sum())}")
    return shots.loc[~exact].copy()


def add_shot_number(shots: pd.DataFrame) -> pd.DataFrame:
    """Number shots that share the same player and clock second.

    shot_number 1 is the only shot in that second. 2 or higher means another
    distinct shot was recorded at the same time, so both rows are kept.
    """
    shots = shots.sort_values(
        SHOT_KEY + ["action_type", "loc_x", "loc_y", "shot_made"]
    ).reset_index(drop=True)
    shots["shot_number"] = shots.groupby(SHOT_KEY, dropna=False).cumcount() + 1

    extra = shots["shot_number"] > 1
    shared_seconds = shots.loc[extra, SHOT_KEY].drop_duplicates().shape[0]
    print(f"Clock seconds with more than one distinct shot: {shared_seconds}")
    print(f"Extra shots kept from those seconds: {int(extra.sum())}")
    return shots


def report_result_mismatch(shots: pd.DataFrame) -> None:
    """Count rows where the made flag disagrees with the event label."""
    made_label = shots["event_type"].str.lower().eq("made shot")
    missed_label = shots["event_type"].str.lower().eq("missed shot")
    mismatch = (made_label & ~shots["shot_made"]) | (missed_label & shots["shot_made"])
    print(f"Rows where event_type and shot_made disagree: {int(mismatch.sum())}")


def save_to_sqlite(shots: pd.DataFrame) -> None:
    """Replace the shots table. A second run overwrites it instead of appending."""
    stored = shots.copy()
    stored["game_date"] = stored["game_date"].dt.strftime("%Y-%m-%d")
    stored["shot_made"] = stored["shot_made"].astype("int64")

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("DROP TABLE IF EXISTS shots")
        stored.to_sql("shots", connection, index=False, if_exists="replace")
        connection.execute(
            """
            CREATE UNIQUE INDEX shot_identity
            ON shots (
                game_id,
                player_id,
                quarter,
                mins_left,
                secs_left,
                shot_number
            )
            """
        )
        row_count = connection.execute("SELECT COUNT(*) FROM shots").fetchone()[0]

    print(f"Saved {row_count} shots to {DB_PATH}")


def main() -> None:
    frames = []
    for filename in SEASON_FILES:
        path = DATA_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Raw file not found: {path}")
        season = standardize_types(load_season(path))
        print(f"Read {filename}: {len(season)} rows")
        frames.append(season)

    shots = pd.concat(frames, ignore_index=True)
    print(f"Combined rows: {len(shots)}")

    report_missing(shots)
    shots = drop_unusable_rows(shots)
    shots = drop_exact_duplicates(shots)
    shots = add_shot_number(shots)
    report_result_mismatch(shots)

    print("Shots by season:")
    for season, count in shots["season_2"].value_counts().sort_index().items():
        print(f"  {season}: {count}")

    save_to_sqlite(shots)


if __name__ == "__main__":
    main()
