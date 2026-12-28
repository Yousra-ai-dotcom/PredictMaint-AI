from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

RAW = ["engine_id", "cycle"] + [f"setting_{i}" for i in range(1, 4)] + [f"sensor_{i}" for i in range(1, 22)]
SIGNALS = RAW[2:]

def validate(df):
    missing = set(RAW) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("No rows")
    df = df[RAW].apply(pd.to_numeric, errors="raise").copy()
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Non-finite values")
    for col in RAW[:2]:
        if (df[col] < 1).any() or (df[col] % 1 != 0).any():
            raise ValueError(f"{col} must contain positive integers")
        df[col] = df[col].astype(int)
    if df.duplicated(RAW[:2]).any():
        raise ValueError("Duplicate engine/cycle")
    return df.sort_values(RAW[:2]).reset_index(drop=True)

def read_raw(path):
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(RAW):
        raise ValueError(f"Expected 26 columns, found {df.shape[1]}")
    df.columns = RAW
    return validate(df)

def load_dataset(folder, subset):
    folder = Path(folder)
    train = read_raw(folder / f"train_{subset}.txt")
    test = read_raw(folder / f"test_{subset}.txt")
    train["rul"] = train.groupby("engine_id").cycle.transform("max") - train.cycle
    offsets = np.loadtxt(folder / f"RUL_{subset}.txt", ndmin=1)
    ids = sorted(test.engine_id.unique())
    if offsets.ndim != 1 or len(ids) != len(offsets) or not np.isfinite(offsets).all() or (offsets < 0).any():
        raise ValueError("Invalid RUL file")
    test["rul"] = test.groupby("engine_id").cycle.transform("max") - test.cycle + test.engine_id.map(dict(zip(ids, offsets)))
    return train, test

def split_engines(df, fraction, seed):
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed).split(df, groups=df.engine_id))
    return df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)

def validation_endpoints(frame, seed):
    # One reproducible pseudo-truncation per held-out engine; never uses test labels.
    rng = np.random.default_rng(seed)
    return np.array([g.index[int(rng.integers(max(0, len(g)//3), len(g)))] for _, g in frame.groupby("engine_id")])

def last_indices(frame):
    return frame.groupby("engine_id", sort=False).tail(1).index.to_numpy()

def make_features(frame, window=5):
    # Causal features only; each engine isolated. No RUL or engine ID in X.
    df = frame.reset_index(drop=True)
    out = df[["cycle"] + SIGNALS].astype(float).copy()
    for col in SIGNALS:
        group = df.groupby("engine_id")[col]
        out[f"{col}_mean"] = group.transform(lambda s: s.rolling(window, min_periods=1).mean())
        out[f"{col}_std"] = group.transform(lambda s: s.rolling(window, min_periods=1).std(ddof=0))
        out[f"{col}_delta"] = group.diff().fillna(0)
    return out

def sequences(x, frame, window, indices=None):
    # Left padded with first observed row; no future measurements.
    indices = np.arange(len(frame)) if indices is None else np.asarray(indices)
    starts = frame.groupby("engine_id").cycle.transform(lambda s: s.index[0]).to_numpy()
    pos = np.maximum(indices[:, None] - np.arange(window-1, -1, -1), starts[indices, None])
    return np.asarray(x, dtype=np.float32)[pos]
