import numpy as np
import pandas as pd
import pytest

from nflcv.features import prepare_plays
from nflcv.game_outcome import prepare_game_states
from nflcv.predict import predict
from nflcv.train import split_games, train


def sample_data() -> pd.DataFrame:
    rows = []
    for season in (2023, 2024):
        for game_number in range(12):
            for play_number in range(10):
                is_pass = (game_number + play_number) % 2 == 0
                rows.append(
                    {
                        "game_id": f"{season}_{game_number:04}",
                        "season": season,
                        "down": play_number % 4 + 1,
                        "ydstogo": 5 + play_number % 6,
                        "yardline_100": 20 + game_number,
                        "game_seconds_remaining": 3600 - play_number * 30,
                        "score_differential": game_number % 7 - 3,
                        "posteam": "AAA" if game_number % 2 else "BBB",
                        "home_team": "AAA",
                        "score_differential": (game_number % 7 - 3)
                        if game_number % 2
                        else -(game_number % 7 - 3),
                        "total_home_score": 21
                        if game_number % 3 == 0
                        else (17 if game_number % 3 == 1 else 14),
                        "total_away_score": 14
                        if game_number % 3 == 0
                        else (17 if game_number % 3 == 1 else 21),
                        "play_type": "pass" if is_pass else "run",
                        "yards_gained": float((play_number + game_number) % 12 - 2),
                        "touchdown": int(play_number == 9),
                    }
                )
    return pd.DataFrame(rows)


def test_prepare_plays_uses_only_pre_play_features_and_run_pass_targets():
    data = sample_data()
    features, play_type, yards = prepare_plays(data)

    assert "touchdown" not in features
    assert "yards_gained" not in features
    assert set(play_type.unique()) == {"run", "pass"}
    assert len(features) == len(data)
    assert np.isfinite(yards).all()


def test_prepare_plays_rejects_missing_schema():
    with pytest.raises(ValueError, match="Missing required"):
        prepare_plays(pd.DataFrame({"game_id": ["g1"]}))


def test_split_games_holds_out_latest_season():
    data = sample_data()
    metadata = data[["game_id", "season"]]

    train_index, test_index, holdout_season = split_games(metadata)

    assert holdout_season == 2024
    assert set(metadata.loc[train_index, "season"]) == {2023}
    assert set(metadata.loc[test_index, "season"]) == {2024}


def test_split_games_keeps_single_season_games_disjoint():
    data = sample_data()
    metadata = data.loc[data["season"] == 2023, ["game_id", "season"]]

    train_index, test_index, holdout_season = split_games(metadata)

    assert holdout_season is None
    assert set(metadata.loc[train_index, "game_id"]).isdisjoint(
        metadata.loc[test_index, "game_id"]
    )


def test_game_states_exclude_final_score_labels():
    data = sample_data()
    features, outcome = prepare_game_states(data)

    assert "total_home_score" not in features
    assert "total_away_score" not in features
    assert set(outcome.unique()) == {"home_win", "away_win", "tie"}
    assert features["home_score_differential"].iloc[0] == -3


def test_train_writes_bundle_and_predictions(tmp_path):
    metrics = train(sample_data(), tmp_path)

    assert metrics["holdout_season"] == 2024
    assert metrics["test_plays"] > 0
    assert (tmp_path / "baseline.joblib").is_file()
    assert (tmp_path / "metrics.json").is_file()

    predictions = predict(
        tmp_path / "baseline.joblib",
        pd.DataFrame([{"down": 1, "ydstogo": 10, "posteam": "AAA"}]),
    )
    assert len(predictions) == 1
    assert {"probability_run", "probability_pass", "expected_yards"} <= set(
        predictions.columns
    )
    assert {
        "probability_home_win",
        "probability_away_win",
        "probability_tie",
    } <= set(predictions.columns)
    assert (
        predictions[["probability_run", "probability_pass"]].sum(axis=1).iloc[0]
        == pytest.approx(1.0)
    )
    assert predictions[
        ["probability_home_win", "probability_away_win", "probability_tie"]
    ].sum(axis=1).iloc[0] == pytest.approx(1.0)
