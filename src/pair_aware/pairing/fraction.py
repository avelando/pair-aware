import numpy as np
import pandas as pd

FRACTION_STREAM = 1


def select_fraction(train: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    sizes = train.groupby("group_id").size().sort_index()
    order = np.random.default_rng([seed, FRACTION_STREAM]).permutation(len(sizes))
    cumulative = sizes.to_numpy()[order].cumsum()
    target = max(1, round(fraction * len(train)))
    count = int(np.searchsorted(cumulative, target)) + 1
    chosen = sizes.index[order[:count]]
    return train[train["group_id"].isin(chosen)].reset_index(drop=True)
