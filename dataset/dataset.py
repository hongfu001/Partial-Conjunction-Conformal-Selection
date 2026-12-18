
import numpy as np
from scipy.stats import multivariate_t

# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------
def gen_data_kd(setting, ydim, n, sig, covar, dim=10):
    X = np.random.uniform(low=-1, high=1, size=n * dim).reshape((n, dim))
    Y = np.zeros((n, ydim))
    cov = np.ones((ydim, ydim)) * sig * covar
    np.fill_diagonal(cov, sig)
    rng = np.random.default_rng(33)

    def f_linear(i):
        return X[:, i % dim] * 2 + X[:, (i + 1) % dim] * (-0.5) + X[:, (i + 2) % dim] + 1.5

    def f_weak(i):
        return X[:, i % dim] + X[:, (i + 2) % dim] ** 2 + 0.5

    def f_strong(i):
        a, b, z = X[:, i % dim], X[:, (i + 1) % dim], X[:, (i + 2) % dim]
        return ((a * b > 0) * (z > 0.5) * (0.25 + z)
                + (a * b <= 0) * (z < -0.5) * (z - 0.25) + 0.75)

    mean_fns = {1: f_linear, 2: f_weak, 3: f_strong,
                4: f_linear, 5: f_weak, 6: f_strong}
    if setting not in mean_fns:
        raise NotImplementedError(f"Unknown setting: {setting}")

    for i in range(ydim):
        Y[:, i] = mean_fns[setting](i)

    if sig != 0:
        if setting <= 3:
            Y += rng.multivariate_normal(mean=np.zeros(ydim), cov=cov, size=n)
        else:
            Y += multivariate_t([0] * ydim, cov, df=3).rvs(size=n)
    return X, Y
