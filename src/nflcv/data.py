from pathlib import Path

import pandas as pd


def load_plays(path: str | Path) -> pd.DataFrame:
    """Load an nflverse play-by-play CSV or Parquet file."""
    source = Path(path)
    if source.suffix == ".parquet":
        return pd.read_parquet(source)
    if source.suffix == ".csv" or source.name.endswith(".csv.gz"):
        return pd.read_csv(source)
    raise ValueError("Input must be a .csv, .csv.gz, or .parquet file.")
