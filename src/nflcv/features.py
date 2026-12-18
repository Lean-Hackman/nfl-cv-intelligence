import pandas as pd

NUMERIC_FEATURES = (
    "down",
    "ydstogo",
    "yardline_100",
    "game_seconds_remaining",
    "half_seconds_remaining",
    "qtr",
    "score_differential",
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
    "shotgun",
    "no_huddle",
)

CATEGORICAL_FEATURES = (
    "posteam",
    "defteam",
    "home_team",
    "roof",
    "surface",
    "game_type",
)

REQUIRED_COLUMNS = ("game_id", "season", "play_type", "yards_gained")


def prepare_plays(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return pre-play features and play-type/yards targets for run and pass plays."""
    missing = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required play-by-play columns: {', '.join(missing)}")

    frame = data.copy()
    frame["season"] = pd.to_numeric(frame["season"], errors="coerce")
    frame["yards_gained"] = pd.to_numeric(frame["yards_gained"], errors="coerce")
    frame["play_type"] = frame["play_type"].astype("string").str.lower()

    frame = frame.dropna(subset=["game_id", "season", "yards_gained", "play_type"])
    frame = frame.loc[frame["play_type"].isin(("run", "pass"))].copy()
    if frame.empty:
        raise ValueError("No valid run/pass plays with yards_gained were found.")

    feature_columns = [
        column
        for column in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
        if column in frame.columns
    ]
    if not feature_columns:
        raise ValueError("No supported pre-play feature columns were found.")

    features = frame.loc[:, feature_columns].copy()
    numeric_columns = [column for column in NUMERIC_FEATURES if column in features]
    for column in numeric_columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    play_type = frame["play_type"].astype(str).rename("play_type")
    yards_gained = frame["yards_gained"].astype(float).rename("yards_gained")
    features.index = frame.index
    play_type.index = frame.index
    yards_gained.index = frame.index
    return features, play_type, yards_gained


def feature_groups(feature_columns: list[str]) -> tuple[list[str], list[str]]:
    numeric = [column for column in NUMERIC_FEATURES if column in feature_columns]
    categorical = [
        column for column in CATEGORICAL_FEATURES if column in feature_columns
    ]
    return numeric, categorical
