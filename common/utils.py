import numpy as np



def eval(criterion, Y, sel):
    """Return (FDP, power) of a selection set under the given criterion."""
    true_reject = np.sum(criterion(Y))
    if len(sel) == 0:
        return 0, 0
    corr_sel = np.sum(criterion(Y[sel]))
    fdp = 1 - corr_sel / len(sel)
    power = corr_sel / true_reject if true_reject != 0 else 0
    return fdp, power



# ---------------------------------------------------------------------------
# Target region and selection criterion
# ---------------------------------------------------------------------------


def choose_boundary_for_partial_conjunction(Y, r, target_rate=0.50):
    """Pick threshold c so that the proportion of samples with r*(y) >= r is close to target_rate."""
    Y = np.asarray(Y)
    grid = np.quantile(Y.ravel(), np.linspace(0.01, 0.99, 1000))
    rates = np.array([(satisfied_count(Y, c) >= r).mean() for c in grid])
    idx = np.argmin(np.abs(rates - target_rate))
    return grid[idx], rates[idx]



def criterion_single(Y, c):
    """Componentwise indicator 1{y_k in R_k} for R_k = (c, +inf)."""
    return Y > c


def satisfied_count(Y, c):
    """r*(y) = sum_k 1{y_k in R_k}."""
    Y = np.asarray(Y)
    if Y.ndim == 1:
        Y = Y.reshape(1, -1)
    return criterion_single(Y, c).sum(axis=1)


def partial_conjunction_criterion(Y, c, r):
    """Alternative H_1^{r/d}: at least r of the d criteria are satisfied."""
    return satisfied_count(Y, c) >= r

