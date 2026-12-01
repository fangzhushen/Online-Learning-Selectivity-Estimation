"""SeqMaxEnt (Algorithm 1) for static databases.

After each round the estimate is the maximum-entropy histogram that satisfies
every equality <v_s, w> = sigma_s observed so far. Only linearly independent
equalities are stored, at most k - 1: a new query is tested against an
orthonormal basis of the span of the stored ones (plus the all-ones row), and a
query in that span has a determined selectivity, so it adds no constraint and
needs no solve.

The maximum-entropy problem is solved through its dual

    min_lambda  log sum_i exp((M^T lambda)_i) - lambda^T c

with L-BFGS-B, started from the previous solution, where M w = c is an
orthonormalized version of the stored equalities. If the result does not meet
the equalities to the requested accuracy, the moment equations
M softmax(M^T lambda) = c are solved by least squares from the L-BFGS-B point
and refined by Newton steps.

The maximum-entropy histogram can have empty cells. A selectivity of exactly 0
or 1 empties the cells of the query (or of its complement) directly; these
cells are removed and the problem is solved on the remaining ones. Cells that
the equalities force to zero without such a query make the dual underflow; they
are then identified by a linear program and removed in the same way.
"""

from dataclasses import dataclass
from decimal import Decimal, localcontext
from time import perf_counter
from typing import Dict, Iterable, List, Tuple

import numpy as np
from scipy.optimize import least_squares, linprog, minimize
from scipy.special import logsumexp


@dataclass(frozen=True)
class SolverProfile:
    residual_target: float      # accuracy target for the observed equalities
    gradient_tolerance: float   # gradient tolerance of L-BFGS-B
    max_iterations: int


def uniform_vector(k: int) -> np.ndarray:
    return np.full(k, 1.0 / k, dtype=float)


def simplex_residual(w: np.ndarray) -> float:
    """Largest violation of nonnegativity or unit mass."""
    return float(max(abs(w.sum() - 1.0), max(0.0, -float(w.min()))))


def _validate_query(values: Iterable[float], dimension: int) -> np.ndarray:
    query = np.asarray(values, dtype=float)
    if query.shape != (dimension,) or not np.all(np.isfinite(query)):
        raise ValueError(f"query must be a finite vector of length {dimension}")
    if np.any(query < 0.0) or np.any(query > 1.0):
        raise ValueError("query coordinates must lie in [0, 1]")
    return query.copy()


def _validate_target(target: float) -> float:
    target = float(target)
    if not np.isfinite(target) or target < 0.0 or target > 1.0:
        raise ValueError("feedback must be a finite scalar in [0, 1]")
    return target


# The linear program that looks for cells forced to zero runs only when a weight
# of the dual solution underflows to this value.
LAZY_FACE_TRIGGER = 0.0


class SeqMaxEnt:
    """Predicts <v, w_t>, where w_t is the maximum-entropy histogram consistent
    with all feedback before round t (w_1 is uniform).

    epsilon is the accuracy target for the observed equalities. With
    strict=False (the setting of all our experiments) a solve that misses the
    target is recorded in ``diagnostics`` and the stream continues; with
    strict=True it raises an error and the update is undone.
    """

    def __init__(self, dimension: int, *, epsilon: float = 1e-8, max_iterations: int = 2000,
                 strict: bool = False, stationarity_tolerance: float = 1e-7) -> None:
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        self.dimension = int(dimension)
        self.profile = SolverProfile(epsilon, min(epsilon * .01, 1e-11), max_iterations)
        self.strict = bool(strict)
        # In strict mode the cells forced to zero are searched for before every
        # solve (a linear program in k variables); otherwise only when the dual
        # solution underflows.
        self.lazy_face = not self.strict
        self._prediction_time_seconds = 0.0
        self._update_time_seconds = 0.0
        self._tolerance_exceeded_updates = 0
        self.stationarity_tolerance = stationarity_tolerance
        self._stationarity_residual = 0.0
        self._entropy_gap = 0.0
        self._max_stationarity_residual = 0.0
        self._max_simplex_residual = 0.0
        self._max_entropy_gap = 0.0
        self._face_lp_calls = 0
        self._face_mass_upper_bound = 0.0
        self._last_dual = None
        self._weights = uniform_vector(self.dimension)
        self._active = np.ones(self.dimension, dtype=bool)
        self._history_queries: List[np.ndarray] = []
        self._history_targets: List[float] = []
        self._basis_matrix = np.empty((0, self.dimension), dtype=float)
        self._basis_targets = np.empty(0, dtype=float)
        self._solver_matrix = np.empty((0, self.dimension), dtype=float)
        self._solver_targets = np.empty(0, dtype=float)
        normalization = np.ones(self.dimension, dtype=float) / np.sqrt(self.dimension)
        self._row_basis = normalization.reshape(1, -1)
        self._row_targets = np.array([1.0 / np.sqrt(self.dimension)])
        self._dual_multipliers = np.empty(0, dtype=float)
        self._dual_warm_start_uses = 0
        self._history_residual_cache = 0.0
        self._solver_calls = 0
        self._solver_time_seconds = 0.0
        self._solver_status = "not_called"
        self._solver_status_history: List[str] = []
        self._solver_failures = 0
        self._solver_retries = 0
        self._solver_iterations = 0
        self._max_solver_residual = 0.0
        self._max_implied_gap = 0.0
        self._degraded_solves = 0

    @staticmethod
    def _rank(matrix: np.ndarray) -> int:
        if matrix.size == 0:
            return 0
        return int(np.linalg.matrix_rank(matrix))

    def _row_tolerance(self, row: np.ndarray) -> float:
        scale = max(1.0, float(np.linalg.norm(row)))
        return (
            64.0
            * np.finfo(float).eps
            * max(row.size, self._row_basis.shape[0])
            * scale
        )

    def _analyze_active_constraint(
        self, query: np.ndarray, target: float
    ) -> Tuple[bool, np.ndarray, float]:
        row = np.asarray(query[self._active], dtype=float)
        if row.size == 0:
            self._max_implied_gap = max(self._max_implied_gap, abs(target))
            if abs(target) > self.profile.residual_target and self.strict:
                raise ValueError("feedback equalities are infeasible")
            return False, np.empty(0), 0.0

        coefficients = self._row_basis @ row
        remainder = row - self._row_basis.T @ coefficients
        # One reorthogonalization pass controls drift over k incremental rows.
        correction = self._row_basis @ remainder
        coefficients += correction
        remainder -= self._row_basis.T @ correction
        norm = float(np.linalg.norm(remainder))
        implied = float(coefficients @ self._row_targets)
        if norm <= self._row_tolerance(row):
            # A query in the span of previous ones has its selectivity already
            # determined, so any gap here is accumulated basis error rather than
            # a genuinely infeasible system: w* always satisfies every observed
            # equality. Record the gap and continue unless running strict.
            gap = abs(implied - target)
            self._max_implied_gap = max(self._max_implied_gap, gap)
            if gap > self.profile.residual_target and self.strict:
                raise ValueError("feedback equalities are infeasible")
            return False, np.empty(0), 0.0
        return True, remainder / norm, (target - implied) / norm

    def _commit_active_constraint(
        self,
        query: np.ndarray,
        target: float,
        orthogonal_row: np.ndarray,
        orthogonal_target: float,
    ) -> None:
        active_row = np.asarray(query[self._active], dtype=float)
        self._solver_matrix = np.vstack([self._solver_matrix, active_row])
        self._solver_targets = np.append(self._solver_targets, target)
        self._row_basis = np.vstack([self._row_basis, orthogonal_row])
        self._row_targets = np.append(self._row_targets, orthogonal_target)
        self._basis_matrix = np.vstack([self._basis_matrix, query])
        self._basis_targets = np.append(self._basis_targets, target)
        self._dual_multipliers = np.append(self._dual_multipliers, 0.0)

    def _rebuild_basis(self) -> None:
        active_indices = np.flatnonzero(self._active)
        active_dimension = active_indices.size
        self._solver_matrix = np.empty((0, active_dimension), dtype=float)
        self._solver_targets = np.empty(0, dtype=float)
        if active_dimension:
            normalization = np.ones(active_dimension) / np.sqrt(active_dimension)
            self._row_basis = normalization.reshape(1, -1)
            self._row_targets = np.array([1.0 / np.sqrt(active_dimension)])
        else:
            self._row_basis = np.empty((0, 0), dtype=float)
            self._row_targets = np.empty(0, dtype=float)

        full_rows: List[np.ndarray] = []
        full_targets: List[float] = []
        for index in np.flatnonzero(~self._active):
            zero_row = np.zeros(self.dimension, dtype=float)
            zero_row[index] = 1.0
            full_rows.append(zero_row)
            full_targets.append(0.0)
        self._basis_matrix = (
            np.vstack(full_rows)
            if full_rows
            else np.empty((0, self.dimension), dtype=float)
        )
        self._basis_targets = np.asarray(full_targets, dtype=float)
        self._dual_multipliers = np.empty(0, dtype=float)

        for query, target in zip(self._history_queries, self._history_targets):
            independent, orthogonal_row, orthogonal_target = (
                self._analyze_active_constraint(query, target)
            )
            if independent:
                self._commit_active_constraint(
                    query, target, orthogonal_row, orthogonal_target
                )

    def _active_constraints(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.flatnonzero(self._active),
            self._solver_matrix,
            self._solver_targets,
        )

    @staticmethod
    def _dual_value_gradient(
        multipliers: np.ndarray, matrix: np.ndarray, targets: np.ndarray
    ) -> Tuple[float, np.ndarray]:
        logits = matrix.T @ multipliers
        log_normalizer = float(logsumexp(logits))
        probabilities = np.exp(logits - log_normalizer)
        value = log_normalizer - float(multipliers @ targets)
        gradient = matrix @ probabilities - targets
        return value, gradient

    def _affine_residual(
        self, active_weights: np.ndarray, matrix: np.ndarray, targets: np.ndarray
    ) -> float:
        if not np.all(np.isfinite(active_weights)):
            return float("inf")
        residual = abs(float(active_weights.sum()) - 1.0)
        if matrix.shape[0]:
            residual = max(
                residual,
                float(np.max(np.abs(matrix @ active_weights - targets))),
            )
        return residual

    @staticmethod
    def _high_precision_solve(matrix: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Solve a small ill-conditioned square equality system accurately."""

        dimension = matrix.shape[0]
        with localcontext() as context:
            context.prec = 80
            coefficients = [
                [Decimal(str(float(value))) for value in row]
                for row in matrix
            ]
            right_hand_side = [Decimal(str(float(value))) for value in targets]
            for column in range(dimension):
                pivot = max(
                    range(column, dimension),
                    key=lambda row: abs(coefficients[row][column]),
                )
                if coefficients[pivot][column] == 0:
                    raise np.linalg.LinAlgError("singular equality system")
                if pivot != column:
                    coefficients[column], coefficients[pivot] = (
                        coefficients[pivot],
                        coefficients[column],
                    )
                    right_hand_side[column], right_hand_side[pivot] = (
                        right_hand_side[pivot],
                        right_hand_side[column],
                    )
                pivot_value = coefficients[column][column]
                for row in range(column + 1, dimension):
                    factor = coefficients[row][column] / pivot_value
                    if factor == 0:
                        continue
                    for entry in range(column, dimension):
                        coefficients[row][entry] -= factor * coefficients[column][entry]
                    right_hand_side[row] -= factor * right_hand_side[column]

            solution = [Decimal(0)] * dimension
            for row in range(dimension - 1, -1, -1):
                remainder = sum(
                    coefficients[row][column] * solution[column]
                    for column in range(row + 1, dimension)
                )
                solution[row] = (
                    right_hand_side[row] - remainder
                ) / coefficients[row][row]
        return np.asarray([float(value) for value in solution], dtype=float)

    def _face_zeros(self, matrix: np.ndarray, targets: np.ndarray,
                    unique_weights: np.ndarray | None = None) -> np.ndarray:
        """Identify a relative-interior face before optimizing entropy.

        Positive coordinates of a feasible LP witness cannot be forced zero.
        For the remaining coordinates, a coordinate-maximization LP supplies
        an upper bound. Ambiguous small positive masses are retained.
        """
        n = matrix.shape[1]
        eq = np.vstack([np.ones(n), matrix])
        rhs = np.r_[1., targets]
        # Orthonormal equations improve the LP conditioning.
        q = self._row_basis
        beta = self._row_targets
        options = {"primal_feasibility_tolerance": 1e-10,
                   "dual_feasibility_tolerance": 1e-10}
        self._face_lp_calls += 1
        interior = linprog(np.r_[np.zeros(n), -1.],
                           A_ub=np.c_[-np.eye(n), np.ones(n)], b_ub=np.zeros(n),
                           A_eq=np.c_[q, np.zeros(len(q))], b_eq=beta,
                           bounds=[(0, None)]*(n+1), method="highs", options=options)
        if not interior.success:
            # Unless strict, an LP solver error does not abort the stream: report
            # no zero cells and let the underflow handling of the dual solve
            # (cold restart, damped Newton, representable floor) proceed.
            self._record_solver_status(f"face_lp:error:{interior.message}")
            if self.strict:
                raise RuntimeError("face LP failed: " + interior.message)
            return np.empty(0, dtype=int)
        # Check against untransformed equalities too.
        face_residual = self._affine_residual(interior.x[:n], matrix, targets)
        if face_residual > self.profile.residual_target:
            self._record_solver_status(f"face_lp:residual {face_residual:.3e}")
            if self.strict:
                raise RuntimeError("face LP failed original equality residual")
            # An inaccurate witness must not justify removing coordinates.
            return np.empty(0, dtype=int)
        if interior.x[-1] > 1e-10:
            return np.empty(0, dtype=int)
        zeros = []
        # A coordinate fixed by the equalities to a value at or below the face
        # tolerance is indistinguishable from zero under exact-feedback rounding
        # (a truly empty bin typically shows up as +-1e-17); keeping it active
        # forces the dual to underflow it.  Values above the tolerance are real.
        fixed_zero_tolerance = max(64*np.finfo(float).eps,
                                   self.profile.residual_target / (10*self.dimension))
        for i in np.flatnonzero(interior.x[:n] <= 1e-10):
            unit = np.eye(1, n, i).ravel()
            coeff = q @ unit
            fixed = np.linalg.norm(unit - q.T @ coeff) <= self._row_tolerance(unit)
            value = float(coeff @ beta)
            if unique_weights is not None:
                value = float(unique_weights[i])
            # Never classify a positively fixed coordinate above tolerance as zero.
            if fixed and value > fixed_zero_tolerance:
                continue
            self._face_lp_calls += 1
            lp = linprog(-unit, A_eq=q, b_eq=beta, bounds=[(0, None)]*n,
                         method="highs", options=options)
            if not lp.success:
                self._record_solver_status(f"face_lp:coordinate_error:{lp.message}")
                if self.strict:
                    raise RuntimeError("coordinate face LP failed: " + lp.message)
                continue   # cannot certify this coordinate as zero; keep it active
            # Max objective has dual upper bound beta @ y for q.T @ y >= e_i.
            y = -lp.eqlin.marginals
            dual_error = max(0., float(np.max(unit - q.T @ y)))
            upper = float(beta @ y) + dual_error  # sum(w)=1
            rounding = 64*np.finfo(float).eps*max(1., np.linalg.norm(y, 1))
            # Total discarded feasible mass is budgeted by epsilon/10 over
            # the entire original domain, not reset after each face reduction.
            face_tolerance = max(rounding, self.profile.residual_target / (10*self.dimension))
            if lp.x[i] <= rounding and upper <= face_tolerance:
                zeros.append(i)
                self._face_mass_upper_bound += max(0., upper)
        return np.asarray(zeros, dtype=int)

    def _certify(self) -> None:
        """Check original history, simplex and active-face KKT stationarity."""
        w = self._weights[self._active]
        history = self._history_residual()
        simplex = simplex_residual(self._weights)
        if not np.all(np.isfinite(w)) or np.any(w <= 0):
            raise RuntimeError("nonpositive/nonfinite weights on active face")
        g = np.log(w) + 1.
        q = self._row_basis
        stationarity = float(np.max(np.abs(g - q.T @ (q @ g))))
        gap = 0.
        if self._last_dual is not None:
            matrix, targets, multipliers = self._last_dual
            gap = abs(float(multipliers @ (matrix @ w - targets)))
        if not np.isfinite(history) or not np.isfinite(simplex):
            raise RuntimeError("nonfinite accuracy diagnostic")
        if np.any(self._weights < 0) or simplex > max(1e-8, self.profile.residual_target):
            raise RuntimeError("entropy solver returned an invalid probability vector")
        if self.strict and history > self.profile.residual_target:
            raise RuntimeError(f"historical residual {history:.3e} exceeds epsilon")
        if self.strict and simplex > self.profile.residual_target:
            raise RuntimeError(f"simplex residual {simplex:.3e} exceeds epsilon")
        if not np.isfinite(stationarity) or not np.isfinite(gap):
            raise RuntimeError("nonfinite optimality diagnostic")
        if self.strict and stationarity > self.stationarity_tolerance:
            raise RuntimeError(f"stationarity residual {stationarity:.3e} exceeds tolerance")
        if self.strict and gap > self.profile.residual_target:
            raise RuntimeError(f"entropy primal-dual discrepancy {gap:.3e} exceeds epsilon")
        self._stationarity_residual = stationarity
        self._entropy_gap = gap
        self._max_stationarity_residual = max(self._max_stationarity_residual, stationarity)
        self._max_simplex_residual = max(self._max_simplex_residual, simplex)
        self._max_entropy_gap = max(self._max_entropy_gap, gap)
        if (history > self.profile.residual_target
                or simplex > self.profile.residual_target
                or stationarity > self.stationarity_tolerance
                or gap > self.profile.residual_target):
            self._tolerance_exceeded_updates += 1

    def _dual_damped_newton(
        self, matrix: np.ndarray, targets: np.ndarray, *, max_logit_step: float = 10.0,
        max_iterations: int = 300
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """Minimise the convex dual by damped Newton steps from zero.

        Used only when L-BFGS-B underflows: along nearly flat dual directions its line
        search accepts steps that push logits below -745.  Here every step reduces the dual
        objective (Armijo) and changes no logit by more than ``max_logit_step``, so weights
        stay representable unless the optimum genuinely lies at the boundary.
        """
        r = matrix.shape[0]
        multipliers = np.zeros(r)
        status = "dual_newton:maxiter"
        for iteration in range(max_iterations):
            logits = matrix.T @ multipliers
            log_normalizer = float(logsumexp(logits))
            weights = np.exp(logits - log_normalizer)
            gradient = matrix @ weights - targets
            value = log_normalizer - float(multipliers @ targets)
            if np.max(np.abs(gradient)) <= self.profile.gradient_tolerance:
                status = f"dual_newton:converged:{iteration}"
                break
            means = matrix @ weights
            hessian = (matrix * weights) @ matrix.T - np.outer(means, means)
            step = np.linalg.lstsq(hessian + 1e-14 * np.eye(r), -gradient, rcond=None)[0]
            if not np.all(np.isfinite(step)) or float(gradient @ step) >= 0:
                step = -gradient
            logit_change = float(np.max(np.abs(matrix.T @ step)))
            if logit_change > max_logit_step:
                step *= max_logit_step / logit_change
            directional = float(gradient @ step)
            scale = 1.0
            for _ in range(50):
                candidate = multipliers + scale * step
                candidate_value = self._dual_value_gradient(candidate, matrix, targets)[0]
                if candidate_value <= value + 1e-4 * scale * directional:
                    multipliers = candidate
                    break
                scale *= 0.5
            else:
                status = f"dual_newton:stalled:{iteration}"
                break
            self._solver_iterations += 1
        logits = matrix.T @ multipliers
        weights = np.exp(logits - logsumexp(logits))
        return multipliers, weights, status

    def _dual_root_recovery(
        self, matrix: np.ndarray, targets: np.ndarray
    ) -> Tuple[np.ndarray, str]:
        """Recover the exponential-family optimum by solving its moment equations."""

        dimension = matrix.shape[1]
        initial = (
            self._dual_multipliers.copy()
            if self._dual_multipliers.shape == (matrix.shape[0],)
            and np.all(np.isfinite(self._dual_multipliers))
            else np.zeros(matrix.shape[0], dtype=float)
        )

        def moments(multipliers: np.ndarray) -> np.ndarray:
            logits = matrix.T @ multipliers
            weights = np.exp(logits - logsumexp(logits))
            return matrix @ weights - targets

        def moment_jacobian(multipliers: np.ndarray) -> np.ndarray:
            logits = matrix.T @ multipliers
            weights = np.exp(logits - logsumexp(logits))
            means = matrix @ weights
            return (matrix * weights) @ matrix.T - np.outer(means, means)

        tolerance = max(
            1e-13, min(1e-10, self.profile.residual_target * 0.01)
        )
        result = least_squares(
            moments,
            initial,
            jac=moment_jacobian,
            method="trf",
            ftol=tolerance,
            xtol=tolerance,
            gtol=tolerance,
            max_nfev=self.profile.max_iterations,
        )
        evaluations = getattr(result, "nfev", 0)
        if np.isscalar(evaluations) and np.isfinite(evaluations):
            self._solver_iterations += int(evaluations)
        status = f"dual_root:{result.status}:{result.message}"
        if not self._optimizer_result_is_finite(result, matrix.shape[0]):
            self._record_solver_status(f"{status}:nonfinite optimizer result")
            raise RuntimeError(f"{status}:nonfinite optimizer result")
        multipliers = np.asarray(result.x, dtype=float)
        # Least-squares termination tests J.T @ residual, which can be small
        # on an ill-conditioned dual before the moments are accurate. Refine
        # the same moment root by Newton steps with residual backtracking.
        for _ in range(30):
            residual_vector = moments(multipliers)
            if (np.max(np.abs(residual_vector)) <= self.profile.residual_target * .01
                    and abs(float(multipliers @ residual_vector)) <= self.profile.residual_target * .1):
                break
            step = np.linalg.lstsq(moment_jacobian(multipliers), -residual_vector,
                                   rcond=1e-14)[0]
            old_norm = np.linalg.norm(residual_vector)
            scale = 1.
            for _ in range(25):
                candidate = multipliers + scale * step
                if np.linalg.norm(moments(candidate)) < old_norm:
                    multipliers = candidate
                    break
                scale *= .5
            else:
                break
            self._solver_iterations += 1
        logits = matrix.T @ multipliers
        weights = np.exp(logits - logsumexp(logits))
        # The moment root is the minimiser of the convex dual D(lambda); a Newton path
        # controlled only by the moment residual can drift towards the boundary, where
        # the moments are nearly met but weights underflow.  Reject such a point and keep
        # the entry point (the L-BFGS-B minimiser) instead.
        entry_value = self._dual_value_gradient(initial, matrix, targets)[0]
        recovered_value = self._dual_value_gradient(multipliers, matrix, targets)[0]
        if (np.any(weights <= 0) or not np.isfinite(recovered_value)
                or recovered_value > entry_value + 1e-10 * max(1., abs(entry_value))):
            multipliers = initial.copy()
            logits = matrix.T @ multipliers
            weights = np.exp(logits - logsumexp(logits))
            status = f"{status}:rejected(dual {recovered_value:.6g} vs entry {entry_value:.6g})"
            self._solver_retries += 1
        residual = self._affine_residual(weights, matrix, targets)
        self._max_solver_residual = max(self._max_solver_residual, residual)
        if residual > self.profile.residual_target:
            status = f"{status}:moment residual {residual:.3e}"
            self._record_solver_status(status)
            if self.strict:
                raise RuntimeError(status)
        self._dual_multipliers = multipliers.copy()
        self._record_solver_status(status)
        return weights, status

    def _set_active_weights(
        self, active_indices: np.ndarray, active_weights: np.ndarray
    ) -> None:
        if not np.all(np.isfinite(active_weights)):
            raise RuntimeError("entropy solver produced nonfinite weights")
        weights = np.zeros(self.dimension, dtype=float)
        weights[active_indices] = active_weights
        self._weights = weights

    @staticmethod
    def _optimizer_result_is_finite(result: object, expected_size: int) -> bool:
        try:
            parameters = np.asarray(getattr(result, "x"), dtype=float)
        except (TypeError, ValueError):
            return False
        if parameters.shape != (expected_size,) or not np.all(np.isfinite(parameters)):
            return False
        for field in ("fun", "jac"):
            value = getattr(result, field, None)
            if value is not None:
                try:
                    finite = np.all(np.isfinite(np.asarray(value, dtype=float)))
                except (TypeError, ValueError):
                    return False
                if not finite:
                    return False
        return True

    def _record_solver_status(self, status: str) -> None:
        self._solver_status = status
        self._solver_status_history.append(status)

    def _transaction_snapshot(self) -> Dict[str, object]:
        """Capture mathematical state without copying the complete history."""

        return {
            "last_dual": self._last_dual,
            "face_mass_upper_bound": self._face_mass_upper_bound,
            "history_length": len(self._history_queries),
            "weights": self._weights.copy(),
            "active": self._active.copy(),
            "basis_matrix": self._basis_matrix.copy(),
            "basis_targets": self._basis_targets.copy(),
            "solver_matrix": self._solver_matrix.copy(),
            "solver_targets": self._solver_targets.copy(),
            "row_basis": self._row_basis.copy(),
            "row_targets": self._row_targets.copy(),
            "dual_multipliers": self._dual_multipliers.copy(),
            "history_residual_cache": self._history_residual_cache,
            "max_solver_residual": self._max_solver_residual,
            "degraded_solves": self._degraded_solves,
            "max_implied_gap": self._max_implied_gap,
        }

    def _restore_transaction(self, snapshot: Dict[str, object]) -> None:
        self._last_dual = snapshot["last_dual"]
        self._face_mass_upper_bound = float(snapshot["face_mass_upper_bound"])
        history_length = int(snapshot["history_length"])
        del self._history_queries[history_length:]
        del self._history_targets[history_length:]
        self._weights = np.asarray(snapshot["weights"], dtype=float)
        self._active = np.asarray(snapshot["active"], dtype=bool)
        self._basis_matrix = np.asarray(snapshot["basis_matrix"], dtype=float)
        self._basis_targets = np.asarray(snapshot["basis_targets"], dtype=float)
        self._solver_matrix = np.asarray(snapshot["solver_matrix"], dtype=float)
        self._solver_targets = np.asarray(snapshot["solver_targets"], dtype=float)
        self._row_basis = np.asarray(snapshot["row_basis"], dtype=float)
        self._row_targets = np.asarray(snapshot["row_targets"], dtype=float)
        self._dual_multipliers = np.asarray(
            snapshot["dual_multipliers"], dtype=float
        )
        self._history_residual_cache = float(snapshot["history_residual_cache"])
        self._max_solver_residual = float(snapshot["max_solver_residual"])
        self._max_implied_gap = float(snapshot["max_implied_gap"])
        self._degraded_solves = int(snapshot["degraded_solves"])

    def _solve_entropy(self) -> None:
        self._solver_calls += 1
        started = perf_counter()
        try:
            while True:
                indices, matrix, targets = self._active_constraints()
                n = len(indices)
                if n == 0:
                    raise ValueError("feedback equalities eliminate the entire simplex")
                self._last_dual = None
                if n == 1:
                    self._set_active_weights(indices, np.ones(1))
                    self._record_solver_status("analytic:singleton_support")
                    return
                if len(matrix) == n - 1:
                    eq, rhs = np.vstack([np.ones(n), matrix]), np.r_[1., targets]
                    weights = np.linalg.solve(eq, rhs)
                    if np.min(weights) <= 0 or self._affine_residual(weights, matrix, targets) > self.profile.residual_target:
                        weights = self._high_precision_solve(eq, rhs)
                    if np.any(weights < 0):
                        # Rounded feedback can put a unique solution just
                        # outside a boundary. Re-identify the face by LP and
                        # re-solve; never clip a negative solution into place.
                        zeros = self._face_zeros(matrix, targets, unique_weights=weights)
                        if not len(zeros):
                            raise RuntimeError("unique equality solution is outside simplex")
                    else:
                        zeros = np.flatnonzero(weights == 0.)
                    status = "analytic:unique_solution"
                elif len(matrix) == 0:
                    self._set_active_weights(indices, uniform_vector(n))
                    self._record_solver_status("analytic:uniform_support")
                    return
                else:
                    zeros = (np.empty(0, dtype=int) if self.lazy_face
                             else self._face_zeros(matrix, targets))
                    status = ""
                if len(zeros):
                    self._active[indices[zeros]] = False
                    self._weights[~self._active] = 0.
                    self._rebuild_basis()
                    self._solver_retries += 1
                    self._record_solver_status("support_recovery:hidden_zero")
                    continue
                if status:
                    self._set_active_weights(indices, weights)
                    self._record_solver_status(status)
                    return
                # Solve the same dual in an orthonormal coordinate system.
                # Reconstruct targets from the raw equations, avoiding incremental
                # target rounding as rank approaches n-1.
                centered = matrix - matrix.mean(axis=1, keepdims=True)
                u, singular, vt = np.linalg.svd(centered, full_matrices=False)
                dual_matrix = vt
                dual_targets = (u.T @ (targets - matrix.mean(axis=1))) / singular
                log_previous = np.log(np.maximum(self._weights[indices], 1e-300))
                initial = dual_matrix @ log_previous
                if np.linalg.norm(initial) > 0:
                    self._dual_warm_start_uses += 1
                result = minimize(
                    lambda x: self._dual_value_gradient(x, dual_matrix, dual_targets),
                    initial, method="L-BFGS-B", jac=True,
                    options={"gtol": self.profile.gradient_tolerance, "ftol": 1e-15,
                             "maxiter": self.profile.max_iterations, "maxls": 40})
                self._solver_iterations += int(result.nit)
                if not self._optimizer_result_is_finite(result, len(matrix)):
                    raise RuntimeError("nonfinite dual optimizer result")
                multipliers = np.asarray(result.x)
                logits = dual_matrix.T @ multipliers
                weights = np.exp(logits - logsumexp(logits))
                cold_restart = ""
                if self.lazy_face and np.any(weights <= LAZY_FACE_TRIGGER):
                    # Underflow or a vanishing weight is the signature of a forced zero: run the face LP now.
                    zeros = self._face_zeros(matrix, targets)
                    if len(zeros):
                        self._active[indices[zeros]] = False
                        self._weights[~self._active] = 0.
                        self._rebuild_basis()
                        self._solver_retries += 1
                        self._record_solver_status("support_recovery:hidden_zero(lazy)")
                        continue
                if np.any(weights <= 0):
                    # The warm start inherited logits near underflow from earlier
                    # solves; those coordinates have zero gradient and
                    # L-BFGS-B cannot leave the region.  The dual is convex, so restart
                    # from zero (uniform weights) and keep the lower dual objective.
                    restart = minimize(
                        lambda x: self._dual_value_gradient(x, dual_matrix, dual_targets),
                        np.zeros(len(dual_matrix)), method="L-BFGS-B", jac=True,
                        options={"gtol": self.profile.gradient_tolerance, "ftol": 1e-15,
                                 "maxiter": self.profile.max_iterations, "maxls": 40})
                    self._solver_iterations += int(restart.nit)
                    self._solver_retries += 1
                    if self._optimizer_result_is_finite(restart, len(matrix)):
                        restart_logits = dual_matrix.T @ np.asarray(restart.x)
                        restart_weights = np.exp(restart_logits - logsumexp(restart_logits))
                        if not np.any(restart_weights <= 0) and restart.fun <= result.fun + 1e-10 * max(1., abs(result.fun)):
                            result, multipliers, weights = restart, np.asarray(restart.x), restart_weights
                            cold_restart = ":cold_restart"
                if np.any(weights <= 0):
                    newton_multipliers, newton_weights, newton_status = self._dual_damped_newton(dual_matrix, dual_targets)
                    self._solver_retries += 1
                    if not np.any(newton_weights <= 0):
                        multipliers, weights = newton_multipliers, newton_weights
                        cold_restart = f":{newton_status}"
                    elif self._affine_residual(newton_weights, matrix, targets) <= self.profile.residual_target:
                        # The converged optimum assigns these coordinates less mass than the
                        # smallest positive double, while the constraints are met to tolerance.
                        # Their true mass need not be zero (a later query may reveal ~1e-6), so
                        # they must stay on the active face: floor them at the smallest positive
                        # double and renormalise (a perturbation below 1e-300 of the optimum).
                        floored = np.maximum(newton_weights, np.finfo(float).tiny)
                        multipliers, weights = newton_multipliers, floored / floored.sum()
                        self._solver_retries += 1
                        cold_restart = f":{newton_status}:underflow_floor"
                moment = dual_matrix @ weights - dual_targets
                if (self._affine_residual(weights, matrix, targets) > min(1e-10, self.profile.residual_target*.1)
                        or abs(float(multipliers @ moment)) > self.profile.residual_target*.1):
                    # Root finding enforces the entropy dual's moment equations;
                    # it does not replace the primal objective by a squared loss.
                    self._solver_retries += 1
                    self._dual_multipliers = multipliers
                    weights, status = self._dual_root_recovery(dual_matrix, dual_targets)
                    multipliers = self._dual_multipliers.copy()
                else:
                    status = f"dual_lbfgs:{result.status}:{result.message}{cold_restart}"
                self._last_dual = (dual_matrix, dual_targets, multipliers)
                self._set_active_weights(indices, weights)
                self._record_solver_status(status)
                return
        except Exception as error:
            self._solver_failures += 1
            self._record_solver_status(f"failed:{type(error).__name__}:{error}")
            raise
        finally:
            self._solver_time_seconds += perf_counter() - started

    def predict(self, query: Iterable[float]) -> float:
        started = perf_counter()
        query_array = _validate_query(query, self.dimension)
        prediction = float(query_array @ self._weights)
        self._prediction_time_seconds += perf_counter() - started
        return prediction

    def update(self, query: Iterable[float], feedback: float) -> None:
        started = perf_counter()
        query_array = _validate_query(query, self.dimension)
        target = _validate_target(feedback)
        snapshot = self._transaction_snapshot()
        try:
            eliminated = np.zeros(self.dimension, dtype=bool)
            if target == 0.0:
                eliminated = query_array > 0.0
            elif target == 1.0:
                eliminated = query_array < 1.0
            newly_eliminated = eliminated & self._active
            if np.any(newly_eliminated):
                self._history_queries.append(query_array)
                self._history_targets.append(target)
                self._active[newly_eliminated] = False
                self._weights[newly_eliminated] = 0.0
                self._rebuild_basis()
                self._solve_entropy()
                self._history_residual_cache = self._compute_history_residual()
            else:
                independent, orthogonal_row, orthogonal_target = (
                    self._analyze_active_constraint(query_array, target)
                )
                self._history_queries.append(query_array)
                self._history_targets.append(target)
                if independent:
                    self._commit_active_constraint(
                        query_array,
                        target,
                        orthogonal_row,
                        orthogonal_target,
                    )
                    self._solve_entropy()
                    self._history_residual_cache = (
                        self._compute_history_residual()
                    )
                else:
                    self._history_residual_cache = max(
                        self._history_residual_cache,
                        abs(float(query_array @ self._weights) - target),
                    )

            history_residual = self._history_residual()
            self._max_solver_residual = max(
                self._max_solver_residual, history_residual
            )
            if history_residual > self.profile.residual_target:
                error = RuntimeError(
                    "maximum historical residual "
                    f"{history_residual:.3e} exceeds profile target "
                    f"{self.profile.residual_target:.3e}"
                )
                if self.strict:
                    self._solver_failures += 1
                    self._record_solver_status(f"failed:{type(error).__name__}:{error}")
                    raise error
            self._certify()
            self._update_time_seconds += perf_counter() - started
        except Exception:
            self._restore_transaction(snapshot)
            raise

    def _compute_history_residual(self) -> float:
        if not self._history_queries:
            return 0.0
        matrix = np.vstack(self._history_queries)
        targets = np.asarray(self._history_targets)
        return float(np.max(np.abs(matrix @ self._weights - targets)))

    def _history_residual(self) -> float:
        return self._history_residual_cache

    @property
    def weights(self) -> np.ndarray:
        return self._weights.copy()

    @property
    def w(self) -> np.ndarray:
        """The current estimate (same attribute name as ONS and FTRL)."""
        return self._weights

    @property
    def max_residual(self) -> float:
        """Largest deviation of an estimate from an earlier observed selectivity."""
        return self._max_solver_residual

    @property
    def active_mask(self) -> np.ndarray:
        return self._active.copy()

    @property
    def basis_matrix(self) -> np.ndarray:
        return self._basis_matrix.copy()

    @property
    def basis_targets(self) -> np.ndarray:
        return self._basis_targets.copy()

    @property
    def diagnostics(self) -> Dict[str, object]:
        effective_rank = self._basis_matrix.shape[0]
        return {
            "solver_calls": self._solver_calls,
            "solver_time_seconds": self._solver_time_seconds,
            "solver_status": self._solver_status,
            "solver_status_history": list(self._solver_status_history),
            "solver_failures": self._solver_failures,
            "solver_retries": self._solver_retries,
            "solver_iterations": self._solver_iterations,
            "dual_warm_start_uses": self._dual_warm_start_uses,
            "stored_independent_constraints": int(self._basis_matrix.shape[0]),
            "effective_rank": int(effective_rank),
            "history_residual": self._history_residual(),
            "max_solver_residual": self._max_solver_residual,
            "degraded_solves": self._degraded_solves,
            "max_implied_gap": self._max_implied_gap,
            "epsilon": self.profile.residual_target,
            "stationarity_tolerance": self.stationarity_tolerance,
            "stationarity_residual": self._stationarity_residual,
            "entropy_discrepancy": self._entropy_gap,
            "max_stationarity_residual": self._max_stationarity_residual,
            "max_simplex_residual": self._max_simplex_residual,
            "max_entropy_discrepancy": self._max_entropy_gap,
            "face_lp_calls": self._face_lp_calls,
            "face_mass_upper_bound": self._face_mass_upper_bound,
            "tolerance_exceeded_updates": self._tolerance_exceeded_updates,
            "numerically_valid": bool(
                self._history_residual() <= self.profile.residual_target
                and simplex_residual(self._weights) <= self.profile.residual_target
                and self._stationarity_residual <= self.stationarity_tolerance
                and self._entropy_gap <= self.profile.residual_target),
            "strict": self.strict,
            "simplex_residual": simplex_residual(self._weights),
            "prediction_time_seconds": self._prediction_time_seconds,
            "update_time_seconds": self._update_time_seconds,
            "active_coordinates": int(self._active.sum()),
            "observed_equalities": len(self._history_queries),
        }
