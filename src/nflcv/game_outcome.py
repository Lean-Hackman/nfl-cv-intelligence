import numpy as np
import pandas as pd

from nflcv.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

GAME_REQUIRED_COLUMNS = (
    "game_id",
    "season",
    "home_team",
    "posteam",
    "score_differential",
    "game_seconds_remaining",
    "total_home_score",
    "total_away_score",
)


def prepare_game_states(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build pre-play game states labeled with the eventual home/away/tie result."""
    missing = sorted(set(GAME_REQUIRED_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError(f"Missing game-outcome columns: {', '.join(missing)}")

    frame = data.copy()
    numeric_columns = (
        "season",
        "score_differential",
        "game_seconds_remaining",
        "total_home_score",
        "total_away_score",
    )
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.dropna(
        subset=[
            "game_id",
            "season",
            "home_team",
            "posteam",
            "score_differential",
            "game_seconds_remaining",
            "total_home_score",
            "total_away_score",
        ]
    ).copy()
    if frame.empty:
        raise ValueError("No complete pre-play game states were found.")

    frame["home_score_differential"] = np.where(
        frame["posteam"].eq(frame["home_team"]),
        frame["score_differential"],
        -frame["score_differential"],
    )
    frame["posteam_is_home"] = frame["posteam"].eq(frame["home_team"]).astype(float)
    frame["game_outcome"] = np.select(
        [
            frame["total_home_score"] > frame["total_away_score"],
            frame["total_home_score"] < frame["total_away_score"],
        ],
        ["home_win", "away_win"],
        default="tie",
    )
    if frame.groupby("game_id")["game_outcome"].nunique().gt(1).any():
        raise ValueError("Final scores are inconsistent within one or more games.")

    available = [
        column
        for column in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
        if column in frame.columns
    ]
    features = frame.loc[:, available].copy()
    features["home_score_differential"] = frame["home_score_differential"]
    features["posteam_is_home"] = frame["posteam_is_home"]

    feature_numeric = [
        column
        for column in (*NUMERIC_FEATURES, "home_score_differential", "posteam_is_home")
        if column in features.columns
    ]
    for column in feature_numeric:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    outcome = frame["game_outcome"].rename("game_outcome")
    return features, outcome
