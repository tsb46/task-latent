"""Separate reproducible evoked structure from ongoing activity in task betas.

Per-run OLS betas are ``B_r + C_r E_r``: the evoked response plus ongoing
activity seen through the design. ``||mean_r B_r||^2`` therefore contains a
noise term with the spatial covariance of ongoing activity. Products of betas
from *different* runs do not, because their errors are independent, so

    M = sum_{r != s} B_r' B_s / (R (R - 1))

is unbiased for ``B' B``. ``M`` is indefinite; its energies and eigenvalues can
be negative and are never clipped. It is never formed: every energy is a linear
function of a small run-by-run Gram matrix.

Shapes in docstrings: T frames, P regressors, V voxels, N nuisance terms, R runs,
C conditions, K rest PCs, Q measures.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from scipy import linalg

# Largest condition number accepted for a single-run design.
MAX_CONDITION = 1e4
# Up to this many runs, sign flips are enumerated (at most 2**12 patterns).
_ENUMERATE_MAX_RUNS = 13


# --------------------------------------------------------------------- GLM


def nuisance_basis(n_frames: int, tr: float, cutoff: float | None = None) -> np.ndarray:
    """Build an orthonormal intercept plus optional cosine drifts.

    Parameters
    ----------
    n_frames : int
        Number of frames in the run.
    tr : float
        Repetition time in seconds.
    cutoff : float, optional
        Include drifts up to this frequency in Hz. None gives only the intercept.

    Returns
    -------
    ndarray, shape (n_frames, N)
        Orthonormal columns; the first is the intercept.

    Raises
    ------
    ValueError
        If the drifts would use up all temporal degrees of freedom.
    """
    # The j-th cosine has j half-cycles per run: frequency j / (2 * duration).
    n_drift = 0 if cutoff is None else int(np.floor(2 * n_frames * tr * cutoff))
    if n_drift >= n_frames - 1:
        raise ValueError("drift cutoff leaves no temporal degrees of freedom")
    t = (np.arange(n_frames) + 0.5) / n_frames
    basis = np.cos(np.pi * t[:, None] * np.arange(n_drift + 1))
    return basis / np.linalg.norm(basis, axis=0)


def residualize(values: np.ndarray, nuisance: np.ndarray) -> np.ndarray:
    """Remove nuisance terms by orthogonal projection.

    Parameters
    ----------
    values : ndarray, shape (T, M)
        Columns to clean, such as regressors or voxels.
    nuisance : ndarray, shape (T, N)
        Orthonormal basis from ``nuisance_basis``.

    Returns
    -------
    ndarray, shape (T, M)
        Part of ``values`` orthogonal to the nuisance terms.
    """
    return values - nuisance @ (nuisance.T @ values)


def ols_map(
    X: np.ndarray, nuisance: np.ndarray, max_condition: float = MAX_CONDITION
) -> np.ndarray:
    """Compute the matrix that turns the data of one run into OLS betas.

    Parameters
    ----------
    X : ndarray, shape (T, P)
        Design matrix.
    nuisance : ndarray, shape (T, N)
        Orthonormal basis from ``nuisance_basis``.
    max_condition : float, default=MAX_CONDITION
        Largest accepted condition number after nuisance removal.

    Returns
    -------
    ndarray, shape (P, T)
        Matrix C such that ``C @ Y`` are the betas of data ``Y``.

    Raises
    ------
    ValueError
        If the design is rank-deficient or badly conditioned.

    Notes
    -----
    Nuisance terms are removed from both design and data. C already annihilates
    them, so ``Y`` need not be residualized.
    """
    U, s, Vt = linalg.svd(residualize(X, nuisance), full_matrices=False)
    # Singular values are sorted, so this is the condition number.
    condition = s[0] / s[-1] if s[-1] > 0 else np.inf
    if X.shape[0] - nuisance.shape[1] < X.shape[1] or condition > max_condition:
        raise ValueError(
            f"single-run design is rank-deficient or badly conditioned: "
            f"{X.shape[1]} regressors, {X.shape[0]} frames, condition {condition:.3g}"
        )
    return (Vt.T / s) @ U.T


def run_betas(
    X: np.ndarray,
    Y: np.ndarray,
    nuisance: np.ndarray,
    max_condition: float = MAX_CONDITION,
) -> np.ndarray:
    """Estimate the OLS betas of one run.

    Parameters
    ----------
    X : ndarray, shape (T, P)
        Design matrix.
    Y : ndarray, shape (T, V)
        BOLD data.
    nuisance : ndarray, shape (T, N)
        Orthonormal basis from ``nuisance_basis``.
    max_condition : float, default=MAX_CONDITION
        Largest accepted condition number after nuisance removal.

    Returns
    -------
    ndarray, shape (P, V)
        Betas adjusted for the nuisance terms.

    Raises
    ------
    ValueError
        If the design is rank-deficient or badly conditioned.
    """
    return ols_map(X, nuisance, max_condition) @ Y


def signal_metric(
    X_runs: Sequence[np.ndarray], nuisance_runs: Sequence[np.ndarray]
) -> np.ndarray:
    """Compute the metric that converts betas to fitted-signal units.

    Parameters
    ----------
    X_runs : sequence of ndarray, shape (T, P)
        Design of every run of one task.
    nuisance_runs : sequence of ndarray, shape (T, N)
        Matching bases from ``nuisance_basis``.

    Returns
    -------
    ndarray, shape (P, P)
        Lower-triangular L with ``L @ L.T = mean_r(X_r.T @ X_r / T_r)``, where the
        designs are residualized.

    Notes
    -----
    ``||L.T @ B @ w||**2`` is the mean squared fitted signal per frame along spatial
    map ``w``. One L is shared by every run, which keeps cross-run products
    unbiased.
    """
    gram = np.zeros((X_runs[0].shape[1],) * 2)
    for X, nuisance in zip(X_runs, nuisance_runs):
        Z = residualize(X, nuisance)
        gram += Z.T @ Z / len(Z)
    return linalg.cholesky(gram / len(X_runs), lower=True)


def distinct_pairs(
    X_runs: Sequence[np.ndarray],
    nuisance_runs: Sequence[np.ndarray],
    max_correlation: float = 0.5,
) -> np.ndarray:
    """Find pairs of runs whose trial timing is not nearly identical.

    Parameters
    ----------
    X_runs : sequence of ndarray, shape (T, P)
        Design of every run of one task.
    nuisance_runs : sequence of ndarray, shape (T, N)
        Matching bases from ``nuisance_basis``.
    max_correlation : float, default=0.5
        Largest correlation between two designs that still counts as distinct.

    Returns
    -------
    ndarray of bool, shape (R, R)
        True for distinct pairs; the diagonal is False.

    Notes
    -----
    Drift that is locked to repeated timing survives the cross-run estimate, so
    these pairs allow a check without it.
    """
    # Runs can differ in length; compare the frames they have in common.
    n = min(len(X) for X in X_runs)
    Z = [residualize(X, q)[:n].ravel() for X, q in zip(X_runs, nuisance_runs)]
    mask = np.corrcoef(np.array(Z)) <= max_correlation
    np.fill_diagonal(mask, False)
    return mask


# ----------------------------------------------------------------- energies


def measure_names(n_components: int, ks: Sequence[int]) -> list[str]:
    """Name the measures returned by ``run_grams``, in order.

    Parameters
    ----------
    n_components : int
        Number of rest PCs.
    ks : sequence of int
        Sizes of the nested rest subspaces.

    Returns
    -------
    list of str
        ``'total'``, then ``'subspace_<k>'`` for each size, then ``'pc_<i>'`` for each
        component, counted from 1.
    """
    return (
        ["total"]
        + [f"subspace_{k}" for k in ks]
        + [f"pc_{i + 1}" for i in range(n_components)]
    )


def run_grams(
    B_runs: np.ndarray,
    W: np.ndarray,
    ks: Sequence[int],
    pc_order: np.ndarray | None = None,
) -> np.ndarray:
    """Compute run-by-run inner products of betas for every measure.

    Parameters
    ----------
    B_runs : ndarray, shape (R, P, V)
        Per-run betas, usually multiplied by the signal metric.
    W : ndarray, shape (V, K)
        Orthonormal rest PCs.
    ks : sequence of int
        Sizes of the nested rest subspaces.
    pc_order : ndarray of int, shape (K,), optional
        New order of the single-component measures only, so that components can be
        matched across rest halves without changing the nested subspaces.

    Returns
    -------
    ndarray, shape (Q, R, R)
        Inner products of each pair of runs: over the whole brain, within each
        subspace and along each PC, ordered as in ``measure_names``.
    """
    B = np.asarray(B_runs)
    # Whole-brain products: treat each run's betas as one long vector.
    flat = B.reshape(len(B), -1)
    total = (flat @ flat.T).astype(float)
    # Projections of each run's betas on the rest PCs, shape (R, P, K).
    A = B @ W
    pcs = np.einsum("rpk,spk->krs", A, A, optimize=True).astype(float)
    # PCs are orthogonal, so the energy in a subspace is a sum over its PCs.
    nested = [pcs[:k].sum(axis=0) for k in ks]
    if pc_order is not None:
        pcs = pcs[pc_order]
    return np.stack([total, *nested, *pcs])


def _pair_mask(n_runs: int, mask: np.ndarray | None) -> np.ndarray:
    """Select pairs of different runs, optionally restricted further.

    Parameters
    ----------
    n_runs : int
        Number of runs.
    mask : ndarray of bool, shape (n_runs, n_runs), or None
        Pairs to allow. None allows all.

    Returns
    -------
    ndarray of bool, shape (n_runs, n_runs)
        Allowed pairs, never including a run with itself.
    """
    off = ~np.eye(n_runs, dtype=bool)
    return off if mask is None else off & mask


def cross_run_energy(gram: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Average the products of different runs.

    Parameters
    ----------
    gram : ndarray, shape (..., R, R)
        Run-by-run inner products.
    mask : ndarray of bool, shape (R, R), optional
        Pairs to include. None uses all pairs of different runs.

    Returns
    -------
    ndarray, shape (...)
        Unbiased estimate of the evoked energy. It may be negative, and is NaN if no
        pair is left.
    """
    mask = _pair_mask(gram.shape[-1], mask)
    if not mask.any():
        return np.full(gram.shape[:-2], np.nan)
    return gram[..., mask].mean(axis=-1)


def naive_energy(gram: np.ndarray, n: int | None = None) -> np.ndarray:
    """Compute the energy of betas averaged over ``n`` runs.

    Parameters
    ----------
    gram : ndarray, shape (..., R, R)
        Run-by-run inner products.
    n : int, optional
        Number of runs averaged. None uses all R runs.

    Returns
    -------
    ndarray, shape (...)
        Energy, averaged over all possible subsets of ``n`` runs.

    Notes
    -----
    Equals ``within / n + (n - 1) / n * cross``, where ``within`` is the mean energy
    of single runs, so no resampling is needed. Ongoing activity enters through
    ``within`` and fades as ``1 / n``.
    """
    n = int(gram.shape[-1]) if n is None else n
    # The diagonal holds each run's product with itself, including its noise.
    within = np.einsum("...rr->...", gram) / gram.shape[-1]
    if n == 1:
        return within
    return within / n + (n - 1) / n * cross_run_energy(gram)


def _derived(cross: np.ndarray, naive: np.ndarray) -> dict[str, np.ndarray]:
    """Derive shares and bias fractions from the two energy estimates.

    Parameters
    ----------
    cross : ndarray, shape (Q,)
        Cross-run energies; the first is the total.
    naive : ndarray, shape (Q,)
        Naive energies of the same measures.

    Returns
    -------
    dict
        ``cross``, ``naive``, ``share`` and ``naive_share`` (relative to the total),
        and ``bias_fraction``, the part of the naive energy that does not reproduce
        across runs. Each has shape (Q,).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "cross": cross,
            "naive": naive,
            "share": cross / cross[0],
            "naive_share": naive / naive[0],
            "bias_fraction": (naive - cross) / naive,
        }


def energy_summary(
    grams: Sequence[np.ndarray], masks: Sequence[np.ndarray | None] | None = None
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Estimate energies summed over tasks, with jackknife standard errors.

    Parameters
    ----------
    grams : sequence of ndarray, shape (Q, R, R)
        One Gram matrix per task; the number of runs may differ between tasks.
    masks : sequence of (ndarray of bool, shape (R, R), or None), optional
        Run pairs to include for each task. None uses all pairs of different runs. Naive
        energies always use every run.

    Returns
    -------
    dict
        The quantities of ``_derived``, each as ``(estimate, SE)`` with shape (Q,).

    Notes
    -----
    The jackknife leaves out one run at a time and adds the variances of the tasks.
    Runs are not bootstrapped: a duplicated run would put its own noise back into
    the cross-run products.
    """
    masks = [None] * len(grams) if masks is None else masks
    cross = np.array([cross_run_energy(g, m) for g, m in zip(grams, masks)])
    naive = np.array([naive_energy(g) for g in grams])
    estimate = _derived(cross.sum(axis=0), naive.sum(axis=0))
    variance = {k: np.zeros_like(v) for k, v in estimate.items()}
    for t, (g, m) in enumerate(zip(grams, masks)):
        n = g.shape[-1]
        replicates = []
        for r in range(n):
            keep = np.delete(np.arange(n), r)
            sub = g[:, keep][:, :, keep]
            # Only this task's estimates change when one of its runs is left out.
            c, v = cross.copy(), naive.copy()
            c[t] = cross_run_energy(sub, None if m is None else m[np.ix_(keep, keep)])
            # Hold the noise level at n runs; only the inputs are perturbed.
            within = np.einsum("...rr->...", sub) / (n - 1)
            v[t] = within / n + (n - 1) / n * cross_run_energy(sub)
            replicates.append(_derived(c.sum(axis=0), v.sum(axis=0)))
        for key in variance:
            values = np.array([rep[key] for rep in replicates])
            variance[key] += (n - 1) / n * ((values - values.mean(axis=0)) ** 2).sum(0)
    return {k: (estimate[k], np.sqrt(variance[k])) for k in estimate}


def sign_flip_test(
    grams: Sequence[np.ndarray],
    masks: Sequence[np.ndarray | None] | None = None,
    n_samples: int = 5000,
    seed: int = 0,
) -> np.ndarray:
    """Test whether cross-run energy exceeds zero by flipping signs of whole runs.

    Parameters
    ----------
    grams : sequence of ndarray, shape (Q, R, R)
        One Gram matrix per task; the number of runs may differ between tasks.
    masks : sequence of (ndarray of bool, shape (R, R), or None), optional
        Run pairs to include for each task. None uses all pairs of different runs.
    n_samples : int, default=5000
        Number of random patterns when they are not all enumerated.
    seed : int, default=0
        Seed for the random patterns.

    Returns
    -------
    ndarray, shape (Q,)
        One-sided p-values, or NaN if a task has no pairs left.

    Notes
    -----
    Without an evoked response, the sign of a run's betas is arbitrary. A single
    task with few runs is enumerated exactly: flipping every run changes nothing, so
    there are ``2**(R - 1)`` patterns, which sets the smallest possible p-value.
    Otherwise patterns are sampled independently for each task.
    """
    masks = [None] * len(grams) if masks is None else masks
    exact = len(grams) == 1 and grams[0].shape[-1] <= _ENUMERATE_MAX_RUNS
    rng = np.random.default_rng(seed)
    observed = np.zeros(grams[0].shape[0])
    # One row that broadcasts to the number of sign patterns.
    null = np.zeros((1, len(observed)))
    # Size of the summed terms, used below as a round-off tolerance.
    scale = np.zeros_like(observed)
    for g, m in zip(grams, masks):
        n = g.shape[-1]
        mask = _pair_mask(n, m)
        if not mask.any():
            return np.full(len(observed), np.nan)
        weighted = np.where(mask, g, 0.0) / mask.sum()
        if exact:
            # Fix the sign of the first run: a global flip gives the same statistic.
            tail = np.array(list(itertools.product((1.0, -1.0), repeat=n - 1)))
            signs = np.column_stack([np.ones(len(tail)), tail])
        else:
            signs = rng.choice((-1.0, 1.0), size=(n_samples, n))
        # Flipping runs r and s multiplies their product by both signs.
        null = null + np.einsum("ir,qrs,is->iq", signs, weighted, signs, optimize=True)
        observed += weighted.sum(axis=(-1, -2))
        scale += np.abs(weighted).sum(axis=(-1, -2))
    # Count ties despite round-off. Sampled p-values add one to include the
    # observed pattern; an exact enumeration already contains it.
    exceed = (null >= observed - 1e-12 * scale).sum(axis=0)
    return exceed / len(null) if exact else (1 + exceed) / (1 + n_samples)


def condition_grams(
    gram: np.ndarray, n_conditions: int
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce products of single-condition betas to run-by-run products.

    Parameters
    ----------
    gram : ndarray, shape (Q, R * C, R * C)
        Inner products of single-condition betas, ordered by run, then condition.
    n_conditions : int
        Number of conditions C in every run.

    Returns
    -------
    same : ndarray, shape (Q, R, R)
        Mean product of a condition with itself.
    different : ndarray, shape (Q, R, R)
        Mean product of two different conditions.

    Raises
    ------
    ValueError
        If there are fewer than two conditions, or the size of ``gram`` is not a
        multiple of ``n_conditions``.
    """
    n_runs, remainder = divmod(gram.shape[-1], n_conditions)
    if remainder or n_conditions < 2:
        raise ValueError("need at least two conditions in every run")
    # Axes: measure, run r, condition in r, run s, condition in s.
    g = gram.reshape(-1, n_runs, n_conditions, n_runs, n_conditions)
    same = np.einsum("qrcsc->qrs", g)
    # All condition pairs minus the matching ones.
    different = g.sum(axis=(2, 4)) - same
    return same / n_conditions, different / (n_conditions * (n_conditions - 1))


def sharing_ratio(
    same: np.ndarray, different: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Measure how similar responses are across conditions.

    Parameters
    ----------
    same : ndarray, shape (Q, R, R)
        Products of the same condition, from ``condition_grams``.
    different : ndarray, shape (Q, R, R)
        Products of different conditions, from ``condition_grams``.

    Returns
    -------
    dict
        Cross-run energies ``same`` and ``different``, and their ``ratio`` (different
        over same), each as ``(estimate, jackknife SE)`` with shape (Q,).

    Notes
    -----
    The ratio is 1 if all conditions evoke one response and 0 if their responses are
    unrelated on average. Only different runs are compared, because conditions of
    one run share the same ongoing activity.
    """

    def estimate(keep: np.ndarray) -> np.ndarray:
        """Compute the three quantities from a subset of runs.

        Parameters
        ----------
        keep : ndarray of int
            Indices of the runs to use.

        Returns
        -------
        ndarray, shape (3, Q)
            Same-condition energy, different-condition energy and their ratio.
        """
        s, d = (cross_run_energy(g[:, keep][:, :, keep]) for g in (same, different))
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.array([s, d, d / s])

    n = same.shape[-1]
    runs = np.arange(n)
    values = estimate(runs)
    replicates = np.array([estimate(np.delete(runs, r)) for r in runs])
    se = np.sqrt((n - 1) / n * ((replicates - replicates.mean(0)) ** 2).sum(0))
    return {k: (values[i], se[i]) for i, k in enumerate(("same", "different", "ratio"))}


# --------------------------------------------------------------- components


def _thin_qr(a: np.ndarray, overwrite_a: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Compute an economic QR decomposition.

    Parameters
    ----------
    a : ndarray, shape (M, N)
        Matrix to decompose.
    overwrite_a : bool, default=False
        Allow ``a`` to be overwritten, which saves memory.

    Returns
    -------
    Q : ndarray, shape (M, min(M, N))
        Orthonormal columns.
    R : ndarray, shape (min(M, N), N)
        Upper-triangular factor.
    """
    # SciPy's return type covers every mode; this one always gives two arrays.
    return cast(
        tuple[np.ndarray, np.ndarray],
        linalg.qr(a, mode="economic", overwrite_a=overwrite_a),
    )


def top_components(B: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute singular values and leading spatial components of betas.

    Parameters
    ----------
    B : ndarray, shape (P, V)
        Betas, with far fewer regressors than voxels.
    k : int
        Largest number of components to return.

    Returns
    -------
    s : ndarray, shape (P,)
        All singular values, in decreasing order.
    V : ndarray, shape (V, <=k)
        Leading right singular vectors. Numerically null ones are dropped.
    """
    # P << V, so work from the small P-by-P Gram matrix.
    evals, U = linalg.eigh((B @ B.T).astype(float))
    s = np.sqrt(np.maximum(evals[::-1], 0))
    keep = s[:k] > 1e-7 * max(s[0], np.finfo(float).tiny)
    U = U[:, ::-1][:, :k][:, keep]
    Q, R = _thin_qr(B.T @ U)
    # QR only removes round-off from already orthogonal columns; undo its signs.
    return s, Q * np.where(np.diag(R) < 0, -1.0, 1.0)


def cross_run_components(
    B_tasks: Sequence[np.ndarray], k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute eigenvalues and leading eigenvectors of the cross-run matrix M.

    Parameters
    ----------
    B_tasks : sequence of ndarray, shape (R, P, V)
        Per-run betas of each task; M is summed over tasks.
    k : int
        Largest number of eigenvectors to return.

    Returns
    -------
    evals : ndarray
        Eigenvalues of M within the span of the betas, in decreasing order. Negative
        values are expected from noise.
    vectors : ndarray, shape (V, <=k)
        Leading eigenvectors with positive eigenvalues.
    """
    # M acts only within the row space of the stacked betas, so its eigenproblem can
    # be solved in the coordinates of a thin QR.
    stacked = np.concatenate([B.reshape(-1, B.shape[-1]) for B in B_tasks])
    Q, T = _thin_qr(stacked.T, overwrite_a=True)
    small = np.zeros((T.shape[0],) * 2)
    offset = 0
    for B in B_tasks:
        n, p = B.shape[:2]
        block = T[:, offset : offset + n * p]
        # Products over r != s equal the product of sums minus the r == s terms.
        summed = block.reshape(-1, n, p).sum(axis=1)
        small += (summed @ summed.T - block @ block.T) / (n * (n - 1))
        offset += n * p
    evals, vectors = linalg.eigh(small)
    evals, vectors = evals[::-1], vectors[:, ::-1]
    # Directions with negative eigenvalues contain no evidence of a response.
    k = min(k, int((evals > 0).sum()))
    return evals, Q @ vectors[:, :k]


def principal_cosines(A: np.ndarray, W: np.ndarray, k: int | None = None) -> np.ndarray:
    """Compute principal-angle cosines between two subspaces.

    Parameters
    ----------
    A : ndarray, shape (V, a)
        Orthonormal basis; may have no columns.
    W : ndarray, shape (V, b)
        Orthonormal basis.
    k : int, optional
        Number of cosines to return. None uses ``min(a, b)``.

    Returns
    -------
    ndarray, shape (k,)
        Cosines in decreasing order, padded with zeros.
    """
    k = int(min(A.shape[1], W.shape[1])) if k is None else k
    out = np.zeros(k)
    if A.shape[1]:
        c = np.clip(linalg.svdvals(A.T @ W), 0, 1)[:k]
        out[: len(c)] = c
    return out


# -------------------------------------------------------------- pseudo-task


def compress(
    Y_runs: Sequence[np.ndarray], W: np.ndarray, block_size: int = 8192
) -> tuple[list[np.ndarray], np.ndarray]:
    """Rotate runs and rest PCs into a space no larger than their number of rows.

    Parameters
    ----------
    Y_runs : sequence of ndarray, shape (T, V)
        BOLD data of every run.
    W : ndarray, shape (V, K)
        Rest PCs to express in the same space.
    block_size : int, default=8192
        Voxels processed at a time, which limits memory use.

    Returns
    -------
    Yc : list of ndarray, shape (T, D)
        Compressed runs, with D at most the total number of frames plus K.
    Wc : ndarray, shape (D, K)
        Compressed rest PCs.

    Notes
    -----
    All inner products between frames and components are preserved, so OLS and
    nuclear-norm fits have the same singular values, energies and angles.
    """
    lengths = [len(Y) for Y in Y_runs]
    n_rows = sum(lengths) + W.shape[1]
    gram = np.zeros((n_rows, n_rows))
    for start in range(0, W.shape[0], block_size):
        sl = slice(start, start + block_size)
        rows = np.vstack([*(Y[:, sl] for Y in Y_runs), W[sl].T]).astype(float)
        gram += rows @ rows.T
    # Factor the Gram matrix as coords @ coords.T and drop its null directions.
    evals, U = linalg.eigh(gram, overwrite_a=True)
    keep = evals > np.finfo(float).eps * n_rows * evals[-1]
    coords = U[:, keep] * np.sqrt(evals[keep])
    # The last block of rows is W; the others are the runs.
    parts = np.split(coords, np.cumsum(lengths))
    return parts[:-1], parts[-1].T


def pseudo_assignment(
    n_task_runs: Sequence[int],
    n_rest_runs: int,
    n_match: Sequence[int],
    n_frames: int,
    rng: np.random.Generator,
) -> list[list[tuple[int, int, int]]]:
    """Randomly pair task designs with rest runs for one pseudo-task draw.

    Parameters
    ----------
    n_task_runs : sequence of int
        Number of available designs for each task.
    n_rest_runs : int
        Number of available rest runs.
    n_match : sequence of int
        Number of pairs to draw for each task.
    n_frames : int
        Number of frames per run; shifts are below this.
    rng : numpy.random.Generator
        Source of randomness; advanced in place.

    Returns
    -------
    list of list of tuple
        Per task, ``(design run, rest run, circular shift in frames)`` triples.

    Notes
    -----
    Neither designs nor rest runs repeat within a task. Different tasks may use the
    same rest run.
    """
    out = []
    for n_runs, n in zip(n_task_runs, n_match):
        designs = rng.permutation(n_runs)[:n]
        rests = rng.permutation(n_rest_runs)[:n]
        shifts = rng.integers(0, n_frames, size=n)
        out.append(
            [(int(d), int(r), int(s)) for d, r, s in zip(designs, rests, shifts)]
        )
    return out


# --------------------------------------------------------------- simulation


def simulate_checks(
    X_tasks: Sequence[Sequence[np.ndarray]],
    tr: float,
    *,
    n_voxels: int = 300,
    n_ongoing: int = 5,
    n_rest: int = 10,
    n_sims: int = 200,
    k: int = 5,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Validate the estimators on simulated BOLD with the given designs.

    Parameters
    ----------
    X_tasks : sequence of sequence of ndarray, shape (T, P)
        Per-run designs of each task.
    tr : float
        Repetition time in seconds.
    n_voxels : int, default=300
        Number of simulated voxels.
    n_ongoing : int, default=5
        Number of spatial components of ongoing activity.
    n_rest : int, default=10
        Number of simulated rest runs used to estimate the rest PCs.
    n_sims : int, default=200
        Number of simulated datasets.
    k : int, default=5
        Number of rest PCs.
    seed : int, default=0
        Random seed.

    Returns
    -------
    dict
        Description of each check to a dictionary with ``passed`` and the numbers
        behind it.

    Notes
    -----
    Ongoing activity has strong spatial components with AR(1) time courses, plus
    white noise. Each dataset is analyzed three times with the same noise: with no
    evoked response, and with one inside or outside the rest subspace.
    """
    from scipy.signal import lfilter

    rng = np.random.default_rng(seed)
    # Orthogonal maps of decreasing strength, on the scale of unit-variance noise.
    spatial = _thin_qr(rng.normal(size=(n_voxels, n_ongoing)))[0].T
    spatial *= np.sqrt(n_voxels) * np.linspace(1.0, 0.5, n_ongoing)[:, None]

    def ongoing(n_frames: int) -> np.ndarray:
        """Simulate the ongoing activity of one run.

        Parameters
        ----------
        n_frames : int
            Number of frames.

        Returns
        -------
        ndarray, shape (n_frames, n_voxels)
            Structured activity plus white noise.
        """
        # The first 50 frames let the AR(1) process settle and are discarded.
        white = rng.normal(size=(n_frames + 50, n_ongoing))
        courses = lfilter([np.sqrt(1 - 0.8**2)], [1, -0.8], white, axis=0)[50:]
        return courses @ spatial + rng.normal(size=(n_frames, n_voxels))

    rest = np.vstack([ongoing(len(X_tasks[0][0])) for _ in range(n_rest)])
    # Rest PCs are estimated, as in the real analysis, rather than taken as known.
    W = linalg.svd(rest - rest.mean(axis=0), full_matrices=False)[2][:k].T
    # Two random maps orthogonal to the rest PCs.
    outside = rng.normal(size=(n_voxels, 2))
    outside = _thin_qr(outside - W @ (W.T @ outside))[0]

    nuisances = [[nuisance_basis(len(X), tr) for X in runs] for runs in X_tasks]
    maps = [[ols_map(X, q) for X, q in zip(r, n)] for r, n in zip(X_tasks, nuisances)]
    metrics = [signal_metric(r, n) for r, n in zip(X_tasks, nuisances)]

    def evoked_betas(maps_2: np.ndarray) -> list[np.ndarray]:
        """Draw true betas on two spatial maps.

        Parameters
        ----------
        maps_2 : ndarray, shape (n_voxels, 2)
            Orthonormal spatial maps.

        Returns
        -------
        list of ndarray, shape (P, n_voxels)
            Betas of each task, scaled to a mean evoked variance of 0.2 per voxel.
        """
        out = []
        for L in metrics:
            B = rng.normal(size=(len(L), 2)) @ maps_2.T
            out.append(B * np.sqrt(0.2 * n_voxels) / np.linalg.norm(L.T @ B))
        return out

    scenarios = {
        "null": [np.zeros((len(L), n_voxels)) for L in metrics],
        "inside": evoked_betas(W[:, :2]),
        "outside": evoked_betas(outside),
    }
    energies = {name: [] for name in scenarios}
    p_values, cosines, brute_error = [], [], 0.0
    for sim in range(n_sims):
        noise = [
            np.array([L.T @ (C @ ongoing(C.shape[1])) for C in runs])
            for runs, L in zip(maps, metrics)
        ]
        # Betas are linear in the data, so the truth can be added to the noise betas.
        for name, truth in scenarios.items():
            B_tasks = [e + L.T @ b for e, L, b in zip(noise, metrics, truth)]
            grams = [run_grams(B, W, [k]) for B in B_tasks]
            total = np.sum([cross_run_energy(g) for g in grams], axis=0)
            energies[name].append(total[:2])
            if name == "null":
                p_values += [sign_flip_test([g])[0] for g in grams]
                mean = np.vstack([B.mean(axis=0) for B in B_tasks])
                cosines.append(principal_cosines(top_components(mean, k)[1], W))
            # Form M explicitly once per scenario, as an independent reference.
            if sim == 0:
                brute = sum(
                    np.mean(
                        [
                            B[r].T @ B[s]
                            for r in range(len(B))
                            for s in range(len(B))
                            if r != s
                        ],
                        axis=0,
                    )
                    for B in B_tasks
                )
                expected = np.array([np.trace(brute), np.trace(W.T @ brute @ W)])
                evals, _ = cross_run_components(B_tasks, k)
                reference = linalg.eigvalsh(brute)[::-1]
                brute_error = max(
                    brute_error,
                    np.abs(energies[name][0] - expected).max() / np.abs(reference[0]),
                    np.abs(evals[:k] - reference[:k]).max() / np.abs(reference[0]),
                )

    stats = {}
    for name, values in energies.items():
        values = np.array(values)
        truth = scenarios[name]
        true_total = sum(np.sum((L.T @ b) ** 2) for L, b in zip(metrics, truth))
        true_inside = sum(np.sum((L.T @ b @ W) ** 2) for L, b in zip(metrics, truth))
        # Deviation from the truth in standard errors of the simulation mean.
        z = (values.mean(0) - [true_total, true_inside]) / (
            values.std(0, ddof=1) / np.sqrt(n_sims)
        )
        stats[name] = {
            "true": [float(true_total), float(true_inside)],
            "mean": values.mean(0).tolist(),
            "z": z.tolist(),
        }
    rate = float(np.mean(np.array(p_values) <= 0.05))
    # Exact attainable level can be just under 5% when few patterns exist.
    margin = 3 * np.sqrt(0.05 * 0.95 / len(p_values))
    share_outside = stats["outside"]["mean"][1] / stats["outside"]["mean"][0]
    mean_cosine = float(np.mean(cosines))
    return {
        "closed form matches brute force": {
            "passed": bool(brute_error < 1e-8),
            "max_relative_error": float(brute_error),
        },
        "nothing evoked: naive looks like rest, cross-run is 0": {
            "passed": bool(
                mean_cosine > 0.8 and np.abs(stats["null"]["z"]).max() < 3.5
            ),
            "naive_mean_cosine": mean_cosine,
            **stats["null"],
        },
        "evoked inside rest subspace: energy recovered": {
            "passed": bool(np.abs(stats["inside"]["z"]).max() < 3.5),
            **stats["inside"],
        },
        "evoked outside rest subspace: share is 0": {
            "passed": bool(abs(share_outside) < 0.05),
            "share": float(share_outside),
            **stats["outside"],
        },
        "sign-flip false-positive rate is 5%": {
            "passed": bool(abs(rate - 0.05) < margin),
            "rate": rate,
            "tolerance": float(margin),
        },
    }
