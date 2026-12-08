"""Small statistics helpers for uncertainty (D5) and robustness (D6).

Every function takes plain arrays/Series and a ``seed`` so results are
reproducible when the notebooks are re-run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def bootstrap_ci(values, statistic=np.median, n_boot: int = 2000,
                 level: float = 0.95, seed: int = 17) -> tuple[float, float, float]:
    """Percentile bootstrap CI of ``statistic`` for one sample.

    Returns (point_estimate, lower, upper).
    """
    values = np.asarray(pd.Series(values).dropna(), dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    boots = np.apply_along_axis(statistic, 1, values[idx])
    alpha = (1 - level) / 2
    low, high = np.quantile(boots, [alpha, 1 - alpha])
    return float(statistic(values)), float(low), float(high)


def bootstrap_diff_ci(a, b, statistic=np.median, n_boot: int = 2000,
                      level: float = 0.95, seed: int = 17) -> tuple[float, float, float]:
    """Bootstrap CI for statistic(a) - statistic(b), resampling each group."""
    a = np.asarray(pd.Series(a).dropna(), dtype=float)
    b = np.asarray(pd.Series(b).dropna(), dtype=float)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = (statistic(rng.choice(a, len(a)))
                    - statistic(rng.choice(b, len(b))))
    alpha = (1 - level) / 2
    low, high = np.quantile(diffs, [alpha, 1 - alpha])
    return float(statistic(a) - statistic(b)), float(low), float(high)


def wilson_ci(successes: int, total: int, level: float = 0.95) -> tuple[float, float, float]:
    """Wilson score interval for a proportion (better than p +/- 1.96 SE)."""
    if total == 0:
        return np.nan, np.nan, np.nan
    z = stats.norm.ppf(1 - (1 - level) / 2)
    p = successes / total
    denom = 1 + z ** 2 / total
    centre = (p + z ** 2 / (2 * total)) / denom
    half = z * np.sqrt(p * (1 - p) / total + z ** 2 / (4 * total ** 2)) / denom
    return p, centre - half, centre + half


def spearman_bootstrap(x, y, n_boot: int = 2000, level: float = 0.95,
                       seed: int = 17) -> dict:
    """Spearman rho, its p-value and a pairs-bootstrap CI."""
    data = pd.DataFrame({"x": x, "y": y}).dropna()
    rho, p_value = stats.spearmanr(data["x"], data["y"])
    rng = np.random.default_rng(seed)
    n = len(data)
    boots = np.empty(n_boot)
    xs, ys = data["x"].to_numpy(), data["y"].to_numpy()
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[i] = stats.spearmanr(xs[idx], ys[idx])[0]
    alpha = (1 - level) / 2
    low, high = np.nanquantile(boots, [alpha, 1 - alpha])
    return {"rho": rho, "p_value": p_value, "ci_low": low, "ci_high": high, "n": n}


def cliffs_delta(a, b) -> float:
    """Cliff's delta effect size in [-1, 1]: P(a > b) - P(a < b).

    |delta| < 0.147 negligible, < 0.33 small, < 0.474 medium, else large
    (Romano et al., 2006).
    """
    a = np.sort(np.asarray(pd.Series(a).dropna(), dtype=float))
    b = np.sort(np.asarray(pd.Series(b).dropna(), dtype=float))
    greater = np.searchsorted(b, a, side="left").sum()
    less = (len(b) - np.searchsorted(b, a, side="right")).sum()
    return float((greater - less) / (len(a) * len(b)))


def cramers_v(x, y) -> float:
    """Cramer's V association between two categorical variables (0 to 1)."""
    table = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 else np.nan


def epsilon_squared(h_statistic: float, n: int) -> float:
    """Effect size for the Kruskal-Wallis H test: H / (n - 1)."""
    return float(h_statistic / (n - 1))


__all__ = ["bootstrap_ci", "bootstrap_diff_ci", "wilson_ci",
           "spearman_bootstrap", "cliffs_delta", "cramers_v", "epsilon_squared"]
