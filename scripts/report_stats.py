"""Statistics over a design's seeds for the comparison report (issue #36,
spec #26), after Agarwal et al., "Deep RL at the Edge of the Statistical
Precipice" (NeurIPS 2021): the interquartile mean and percentile bootstrap
confidence intervals over runs, and the probability of improvement."""
import numpy as np


def iqm(values):
    """Interquartile mean: the mean after cutting a quarter of the values,
    rounded down, from each end (scipy.stats.trim_mean(values, 0.25), as in
    rliable). Missing (NaN) values are left out; NaN if none are left."""
    values = np.sort(_present(values))
    if values.size == 0:
        return float("nan")
    cut = int(0.25 * values.size)
    return float(values[cut:values.size - cut].mean())


def _present(values):
    values = np.asarray(values, dtype=float)
    return values[~np.isnan(values)]


def probability_of_improvement(x, y, higher_is_better=True):
    """P(X > Y): the chance a random seed of X beats a random seed of Y,
    over every pair of their values, a tie counting half. Missing (NaN)
    values are left out; NaN if either side has none left."""
    x, y = _present(x), _present(y)
    if x.size == 0 or y.size == 0:
        return float("nan")
    if not higher_is_better:
        x, y = -x, -y
    wins = (x[:, None] > y[None, :]).sum()
    ties = (x[:, None] == y[None, :]).sum()
    return float((wins + 0.5 * ties) / (x.size * y.size))


BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 0  # fixed, so a report regenerated from the same runs is identical


def bootstrap_ci(values, level=0.95, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED):
    """Percentile bootstrap interval (low, high) of the IQM: `reps`
    resamples of the values with replacement, drawn from `seed`. Missing
    (NaN) values are left out; (NaN, NaN) if none are left."""
    values = _present(values)
    if values.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    samples = np.sort(values[rng.integers(0, values.size,
                                          (reps, values.size))], axis=1)
    cut = int(0.25 * values.size)
    stats = samples[:, cut:values.size - cut].mean(axis=1)
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(stats, [tail, 100 - tail])
    return float(low), float(high)
