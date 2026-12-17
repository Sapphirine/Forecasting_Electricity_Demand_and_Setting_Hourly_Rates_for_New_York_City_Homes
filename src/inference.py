"""Paired, non-wrapping daily blocks and descriptive Newey-West/Holm comparisons."""
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.special import ndtr


@lru_cache(maxsize=12)
def block_starts(n, length, draws=4000, seed=6893):
    if not 1 <= length < n:
        raise ValueError("A moving block must be shorter than the series")
    starts = np.random.default_rng(seed).integers(
        0, n - length + 1, (draws, (n + length - 1) // length))
    starts.setflags(write=False)
    return starts


def block_means(series, length, draws=4000, seed=6893):
    """Sample consecutive calendar-day blocks, truncating only the final block."""
    x = np.asarray(series, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected a finite vector")
    starts = block_starts(len(x), length, draws, seed)
    sizes = np.full(starts.shape[1], length)
    sizes[-1] -= sizes.sum() - len(x)
    sums = np.r_[0., x.cumsum()]
    return (sums[starts + sizes] - sums[starts]).sum(axis=1) / len(x)


def hac(x, lag):
    """Two-sided asymptotic paired loss-differential test with Bartlett weights."""
    x = np.asarray(x, float)
    if not 0 <= lag < len(x) or x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Invalid loss differential or bandwidth")
    y = x - x.mean()
    s = y @ y + 2 * sum((1 - k / (lag + 1)) * (y[k:] @ y[:-k]) for k in range(1, lag + 1))
    se = np.sqrt(max(s, 0.)) / len(y)
    p = 2 * ndtr(-abs(x.mean()) / se) if se > 0 else float(np.isclose(x.mean(), 0.))
    return se, p


def holm(p):
    values = np.asarray(p, float)
    if not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Expected finite probabilities")
    order = np.argsort(values, kind="stable")
    out = np.empty_like(values)
    adjusted = values[order] * np.arange(len(values), 0, -1)
    out[order] = np.minimum(1., np.maximum.accumulate(adjusted))
    return out


def paired(deltas, family, lengths=(7, 14, 28)):
    """Daily contrasts in original units. Holm family includes all columns per bandwidth."""
    if deltas.empty or not deltas.index.equals(pd.date_range(deltas.index[0], periods=len(deltas))):
        raise ValueError("Expected continuous local calendar dates")
    rows = []
    for length in lengths:
        if length * 2 > len(deltas):
            continue
        for label, x in deltas.items():
            lo, hi = np.quantile(block_means(x, length), [.025, .975])
            se, p = hac(x, length - 1)
            rows.append(dict(family=family, contrast=label, days=len(x), block_days=length,
                             mean=x.mean(), lo=lo, hi=hi, hac_se=se, p=p,
                             positive_days=(x > 1e-9).sum(), negative_days=(x < -1e-9).sum()))
    if not rows:
        raise ValueError("At least two calendar blocks are required")
    result = pd.DataFrame(rows)
    result["p_holm"] = result.groupby("block_days").p.transform(holm)
    return result
