from pathlib import Path

import pandas as pd
from scipy.io import arff


def load_arff_dataset(file_path: str | Path):
    """Load the UCI ARFF file and return numeric features X and binary target y."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}\n"
            "Download 1year.arff from the UCI Polish Companies Bankruptcy page "
            "and place it in the project's data folder."
        )

    records, _metadata = arff.loadarff(file_path)
    df = pd.DataFrame(records)

    # scipy may represent ARFF nominal values such as class as bytes.
    for column in df.columns:
        if df[column].dtype == object:
            df[column] = df[column].map(
                lambda value: value.decode("utf-8") if isinstance(value, bytes) else value
            )

    target_column = next((c for c in df.columns if c.lower() == "class"), None)
    if target_column is None:
        raise ValueError(f"Could not find a 'class' target column. Found: {list(df.columns)}")

    y = pd.to_numeric(df.pop(target_column), errors="coerce")
    if y.isna().any():
        raise ValueError("The target column contains values that could not be converted to 0/1.")

    X = df.apply(pd.to_numeric, errors="coerce")
    classes = sorted(y.unique().tolist())
    if classes != [0, 1]:
        raise ValueError(f"Expected target labels 0 and 1, but found {classes}.")

    y = y.astype("int8")
    return X, y
