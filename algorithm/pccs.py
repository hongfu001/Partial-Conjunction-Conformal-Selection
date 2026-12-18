import numpy as np
from common import partial_conjunction_criterion

# ---------------------------------------------------------------------------
# Conformal p-values, BH, and evaluation
# ---------------------------------------------------------------------------

def conf_pval(calib_scores, test_scores):
    """Randomized conformal p-values (random tie-breaking)."""
    calib_scores = np.asarray(calib_scores)
    ntest = len(test_scores)
    pval = np.zeros(ntest)
    for j in range(ntest):
        n_less = np.sum(calib_scores < test_scores[j])
        n_tie = np.sum(calib_scores == test_scores[j])
        pval[j] = (n_less + (n_tie + 1) * np.random.uniform(0, 1)) / (len(calib_scores) + 1)
    return pval


def BH(pvals, q):
    """Benjamini-Hochberg procedure; returns indices of selected test points."""
    pvals = np.asarray(pvals)
    ntest = len(pvals)
    order = np.argsort(pvals, kind="mergesort")
    thresholds = q * np.arange(1, ntest + 1) / ntest
    below = np.nonzero(pvals[order] <= thresholds)[0]
    if len(below) == 0:
        return np.array([], dtype=int)
    return order[: below.max() + 1]



# ---------------------------------------------------------------------------
# PCCS: conjunction-aware nonconformity scores (Algorithm 1)
# ---------------------------------------------------------------------------

def signed_margin(Ypred, c):
    """Signed margin for the half-line region (c, +inf): D_k(z, R_k) = z - c."""
    return Ypred - c


def rth_largest_margin(margins, r):
    """D^{down}_[r](x): r-th largest signed margin across the d components."""
    d = margins.shape[1]
    # r-th largest == (d - r + 1)-th smallest
    return np.partition(margins, d - r, axis=1)[:, d - r]


def pccs_pvalues(Ycalib, Ypred_calib, Ypred_test, c, r, M=1000.0):
    """Practical conformal p-values of PCCS for the global r-out-of-d rule."""
    Ycalib = np.asarray(Ycalib)
    Ypred_calib = np.asarray(Ypred_calib)
    Ypred_test = np.asarray(Ypred_test)

    if Ycalib.ndim != 2 or Ypred_calib.shape != Ycalib.shape:
        raise ValueError("Ycalib and Ypred_calib must be 2-D arrays of the same shape.")
    if Ypred_test.ndim != 2 or Ypred_test.shape[1] != Ycalib.shape[1]:
        raise ValueError("Ypred_test must be 2-D with the same number of components as Ycalib.")
    if not 1 <= r <= Ycalib.shape[1]:
        raise ValueError("r must lie in {1, ..., d}.")
    if M <= 0:
        raise ValueError("M must be positive.")

    D_calib = rth_largest_margin(signed_margin(Ypred_calib, c), r)
    D_test = rth_largest_margin(signed_margin(Ypred_test, c), r)

    # Calibration (oracle) scores, Eq. (5)
    V_calib = M * partial_conjunction_criterion(Ycalib, c, r).astype(float) - D_calib
    # Test scores via null-branch substitution, Eq. (7)
    V_test = -D_test

    # Rank-based conformal p-values, Eq. (8)
    return conf_pval(V_calib, V_test)


def pccs_select(Ycalib, Ypred_calib, Ypred_test, c, r, q, M=1000.0):
    """PCCS selection set: conformal p-values + BH at level q (Algorithm 3)."""
    pvals = pccs_pvalues(Ycalib, Ypred_calib, Ypred_test, c, r, M)
    return BH(pvals, q)

