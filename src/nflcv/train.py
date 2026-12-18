import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    mean_absolute_error,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from nflcv.data import load_plays
from nflcv.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, feature_groups, prepare_plays
from nflcv.game_outcome import prepare_game_states


def split_games(
    metadata: pd.DataFrame,
) -> tuple[pd.Index, pd.Index, int | None]:
    """Hold out the latest full season, or whole games if only one season is present."""
    seasons = sorted(metadata["season"].unique())
    if len(seasons) >= 2:
        holdout_season = seasons[-1]
        train_index = metadata.index[metadata["season"] < holdout_season]
        test_index = metadata.index[metadata["season"] == holdout_season]
        if train_index.empty or test_index.empty:
            raise ValueError("Could not create a chronological season split.")
        return train_index, test_index, int(holdout_season)

    if metadata["game_id"].nunique() < 2:
        raise ValueError("At least two games are required for a train/test split.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_positions, test_positions = next(
        splitter.split(metadata, groups=metadata["game_id"])
    )
    return metadata.index[train_positions], metadata.index[test_positions], None


def make_model(
    numeric_columns: list[str],
    categorical_columns: list[str],
    estimator: HistGradientBoostingClassifier | HistGradientBoostingRegressor,
) -> Pipeline:
    transformers = []
    if numeric_columns:
        transformers.append(
            (
                "numeric",
                SimpleImputer(strategy="median", add_indicator=True),
                numeric_columns,
            )
        )
    if categorical_columns:
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    preprocessor = ColumnTransformer(
        transformers,
        remainder="drop",
        sparse_threshold=0,
    )
    return Pipeline([("features", preprocessor), ("estimator", estimator)])


def train(data: pd.DataFrame, output_dir: str | Path) -> dict[str, int | float | None]:
    features, play_type, yards_gained = prepare_plays(data)
    game_features, game_outcome = prepare_game_states(data)

    metadata = data.loc[features.index, ["game_id", "season"]].copy()
    metadata["season"] = pd.to_numeric(metadata["season"], errors="coerce")
    valid = metadata["season"].notna()
    features = features.loc[valid]
    play_type = play_type.loc[valid]
    yards_gained = yards_gained.loc[valid]
    metadata = metadata.loc[valid]

    train_index, test_index, holdout_season = split_games(metadata)
    numeric_columns, categorical_columns = feature_groups(list(features.columns))

    play_model = make_model(
        numeric_columns,
        categorical_columns,
        HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.08,
            l2_regularization=1.0,
            min_samples_leaf=10,
            random_state=42,
        ),
    )
    yards_model = make_model(
        numeric_columns,
        categorical_columns,
        HistGradientBoostingRegressor(
            max_iter=100,
            learning_rate=0.08,
            l2_regularization=1.0,
            min_samples_leaf=10,
            random_state=42,
        ),
    )

    play_model.fit(features.loc[train_index], play_type.loc[train_index])
    yards_model.fit(features.loc[train_index], yards_gained.loc[train_index])

    probabilities = play_model.predict_proba(features.loc[test_index])
    predictions = play_model.predict(features.loc[test_index])
    yard_predictions = yards_model.predict(features.loc[test_index])

    game_metadata = data.loc[game_features.index, ["game_id", "season"]].copy()
    game_metadata["season"] = pd.to_numeric(game_metadata["season"], errors="coerce")
    valid_game_states = game_metadata["season"].notna()
    game_features = game_features.loc[valid_game_states]
    game_outcome = game_outcome.loc[valid_game_states]
    game_metadata = game_metadata.loc[valid_game_states]
    game_train_index, game_test_index, game_holdout_season = split_games(game_metadata)

    game_numeric_columns = [
        *[column for column in NUMERIC_FEATURES if column in game_features],
        "home_score_differential",
        "posteam_is_home",
    ]
    game_categorical_columns = [column for column in CATEGORICAL_FEATURES if column in game_features]
    game_model = make_model(
        game_numeric_columns,
        game_categorical_columns,
        HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.08,
            l2_regularization=1.0,
            min_samples_leaf=10,
            random_state=42,
        ),
    )
    game_model.fit(
        game_features.loc[game_train_index],
        game_outcome.loc[game_train_index],
    )
    game_probabilities = game_model.predict_proba(game_features.loc[game_test_index])
    game_predictions = game_model.predict(game_features.loc[game_test_index])

    metrics = {
        "train_plays": int(len(train_index)),
        "test_plays": int(len(test_index)),
        "holdout_season": holdout_season,
        "play_type_accuracy": float(
            accuracy_score(play_type.loc[test_index], predictions)
        ),
        "play_type_log_loss": float(
            log_loss(
                play_type.loc[test_index],
                probabilities,
                labels=play_model.classes_,
            )
        ),
        "yards_mae": float(
            mean_absolute_error(yards_gained.loc[test_index], yard_predictions)
        ),
        "yards_rmse": float(
            root_mean_squared_error(yards_gained.loc[test_index], yard_predictions)
        ),
        "game_train_states": int(len(game_train_index)),
        "game_test_states": int(len(game_test_index)),
        "game_holdout_season": game_holdout_season,
        "game_result_accuracy": float(
            accuracy_score(
                game_outcome.loc[game_test_index],
                game_predictions,
            )
        ),
        "game_result_log_loss": float(
            log_loss(
                game_outcome.loc[game_test_index],
                game_probabilities,
                labels=game_model.classes_,
            )
        ),
    }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "play_type_model": play_model,
            "yards_model": yards_model,
            "game_outcome_model": game_model,
            "feature_columns": list(features.columns),
            "game_feature_columns": list(game_features.columns),
            "numeric_columns": numeric_columns,
            "categorical_columns": categorical_columns,
            "classes": [str(label) for label in play_model.classes_],
            "game_outcomes": [str(label) for label in game_model.classes_],
        },
        destination / "baseline.joblib",
    )
    (destination / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the NFL play-prediction baseline."
    )
    parser.add_argument("data", type=Path, help="nflverse play-by-play CSV or Parquet")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts"),
        help="Directory for the model bundle and evaluation metrics",
    )
    args = parser.parse_args()

    metrics = train(load_plays(args.data), args.output)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
