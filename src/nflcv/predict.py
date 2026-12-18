from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def predict(model_path: str | Path, plays: pd.DataFrame) -> pd.DataFrame:
    """Predict run/pass probabilities and expected yards for pre-play rows."""
    bundle = joblib.load(model_path)
    features = plays.reindex(columns=bundle["feature_columns"])
    probabilities = bundle["play_type_model"].predict_proba(features)
    result = pd.DataFrame(
        probabilities,
        columns=[
            f"probability_{label}"
            for label in bundle["play_type_model"].classes_
        ],
        index=plays.index,
    )
    result["expected_yards"] = bundle["yards_model"].predict(features)

    game_features = plays.reindex(columns=bundle["game_feature_columns"]).copy()
    if {"posteam", "home_team", "score_differential"} <= set(plays.columns):
        is_home = plays["posteam"].eq(plays["home_team"])
        game_features["posteam_is_home"] = is_home.astype(float)
        game_features["home_score_differential"] = np.where(
            is_home,
            pd.to_numeric(plays["score_differential"], errors="coerce"),
            -pd.to_numeric(plays["score_differential"], errors="coerce"),
        )
    game_probabilities = bundle["game_outcome_model"].predict_proba(game_features)
    for index, label in enumerate(bundle["game_outcome_model"].classes_):
        result[f"probability_{label}"] = game_probabilities[:, index]
    return result
