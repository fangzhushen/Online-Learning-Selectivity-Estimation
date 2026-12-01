"""Algorithms for dynamic databases, and the comparator used to measure regret.

ONS (Online Newton Step) is run under squared loss and FTRL under absolute
loss. Both start from the uniform histogram, predict <v, w_t> and update w_t
with the revealed selectivity. best_fixed_sq and best_fixed_abs return the
loss of the best fixed histogram in hindsight.
"""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack
from scipy.special import logsumexp


def project_simplex(v):
    """Euclidean projection onto the probability simplex (Duchi et al., 2008)."""
    v = np.asarray(v, dtype=float)
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, len(v) + 1) > (css - 1.0))[0][-1]
    theta = (css[rho] - 1.0) / (rho + 1.0)
    return np.maximum(v - theta, 0.0)


def _clip01(x):
    return float(min(1.0, max(0.0, x)))


class ONS:
    """Online Newton Step (Hazan et al., 2007) for the squared loss on the simplex.

    The parameters are those of the analysis: gamma = min(1 / (G D), alpha) / 2
    and eps = 1 / (gamma D)^2 with D = sqrt(2), G = 2 sqrt(k) and alpha = 1/2.
    After every round, A accumulates the outer product of the gradient, and the
    Newton step is projected back onto the simplex in the norm induced by A,

        Pi_A(y) = argmin_{w in simplex} (w - y)^T A (w - y).

    This projection has no closed form. We compute it by accelerated projected
    gradient. The condition number of A = eps I + sum_t g_t g_t^T is at most
    1 + sum_t |g_t|^2 / eps, which stays close to one here, so a few iterations
    reach machine precision.
    """

    def __init__(self, k, tol=1e-13, max_iter=5000):
        D, G, alpha = np.sqrt(2.0), 2.0 * np.sqrt(k), 0.5
        self.k = k
        self.gamma = 0.5 * min(1.0 / (G * D), alpha)
        self.eps = 1.0 / (self.gamma ** 2 * D ** 2)
        self.A = self.eps * np.eye(k)
        self.Ainv = np.eye(k) / self.eps
        self.w = np.full(k, 1.0 / k)
        self.tol, self.max_iter = tol, max_iter
        self._p = 0.0
        self._trace = float(self.eps)  # eps + sum_t |g_t|^2 >= lambda_max(A)
        self.max_projection_iterations = 0

    def predict(self, v):
        self._p = float(v @ self.w)
        return _clip01(self._p)

    def update(self, v, sigma):
        g = 2.0 * (self._p - sigma) * v
        self._trace += float(g @ g)
        self.A += np.outer(g, g)
        Ag = self.Ainv @ g  # Sherman-Morrison
        self.Ainv -= np.outer(Ag, Ag) / (1.0 + float(g @ Ag))
        self.w = self._project(self.w - (1.0 / self.gamma) * (self.Ainv @ g))

    def _project(self, y):
        A = self.A
        L, mu = 2.0 * self._trace, 2.0 * float(self.eps)
        beta = (np.sqrt(L) - np.sqrt(mu)) / (np.sqrt(L) + np.sqrt(mu))
        w = project_simplex(y)
        z = w.copy()
        for iteration in range(1, self.max_iter + 1):
            w_new = project_simplex(z - (2.0 * (A @ (z - y))) / L)
            step = float(np.max(np.abs(w_new - w)))
            z = w_new + beta * (w_new - w)
            w = w_new
            if step <= self.tol:
                break
        self.max_projection_iterations = max(self.max_projection_iterations, iteration)
        return w


class FTRL:
    """FTRL on the linearized absolute loss.

    G_t is the sum of the subgradients g_s = sign(<v_s, w_s> - sigma_s) v_s.
    With the negative-entropy regularizer (range and linear queries), w_{t+1}
    is proportional to exp(-eta G_t) and eta = sqrt(ln k / T). With the squared
    l2 regularizer (point queries), w_{t+1} is the projection of -eta G_t / 2
    onto the simplex and eta = sqrt(2 / T). Both learning rates need the
    horizon T in advance.
    """

    def __init__(self, k, T, regularizer="entropy"):
        if regularizer not in ("entropy", "l2"):
            raise ValueError("regularizer must be 'entropy' or 'l2'")
        self.k = k
        self.regularizer = regularizer
        self.eta = np.sqrt(np.log(k) / T) if regularizer == "entropy" else np.sqrt(2.0 / T)
        self.G = np.zeros(k)
        self.w = np.full(k, 1.0 / k)
        self._p = 0.0

    def predict(self, v):
        self._p = float(v @ self.w)
        return _clip01(self._p)

    def update(self, v, sigma):
        self.G += np.sign(self._p - sigma) * v
        if self.regularizer == "entropy":
            z = -self.eta * self.G
            self.w = np.exp(z - logsumexp(z))
        else:
            self.w = project_simplex(-self.eta * self.G / 2.0)


def best_fixed_sq(V, sigma, iters=3000, tol=1e-10):
    """min over the simplex of sum_t (<v_t, w> - sigma_t)^2, by projected FISTA.

    Stops when both the iterate and the objective change by at most tol.
    Returns the minimizer and its loss."""
    V = np.asarray(V, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    k = V.shape[1]
    G = V.T @ V
    h = V.T @ sigma
    L = 2.0 * float(np.linalg.eigvalsh(G)[-1]) + 1e-12
    w = np.full(k, 1.0 / k)
    y = w.copy()
    tprev = 1.0
    prev_obj = np.inf
    for _ in range(iters):
        g = 2.0 * (G @ y - h)
        w_new = project_simplex(y - g / L)
        tnew = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tprev ** 2))
        y = w_new + (tprev - 1.0) / tnew * (w_new - w)
        obj = float(np.sum((V @ w_new - sigma) ** 2))
        if np.linalg.norm(w_new - w, ord=2) <= tol and abs(prev_obj - obj) <= tol:
            w = w_new
            break
        w, tprev, prev_obj = w_new, tnew, obj
    return w, float(np.sum((V @ w - sigma) ** 2))


def best_fixed_abs(V, sigma):
    """min over the simplex of sum_t |<v_t, w> - sigma_t|, as a linear program (HiGHS).

    Returns the minimizer and its loss."""
    V = np.asarray(V, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    T, k = V.shape
    # variables: w (k), then the positive and negative parts of the T residuals
    c = np.concatenate([np.zeros(k), np.ones(2 * T)])
    A_eq = vstack([
        hstack([csr_matrix(V), eye(T, format="csr"), -eye(T, format="csr")]),
        hstack([csr_matrix(np.ones((1, k))), csr_matrix((1, 2 * T))]),
    ]).tocsr()
    b_eq = np.concatenate([sigma, [1.0]])
    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * (k + 2 * T), method="highs")
    if not res.success:
        raise RuntimeError(f"LP failed: {res.message}")
    w = np.maximum(res.x[:k], 0.0)
    w /= w.sum()
    return w, float(np.sum(np.abs(V @ w - sigma)))
