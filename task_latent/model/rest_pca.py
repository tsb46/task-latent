"""Pooled, voxel-centered spatial PCA for independent rest runs."""

import warnings

import numpy as np
import sklearn
from sklearn.decomposition import PCA

_EXACT_MAX_ELEMENTS = 2_000_000


def _positive_int(value, name, *, allow_zero=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")  # noqa: TRY004
    if value < (0 if allow_zero else 1):
        raise ValueError(
            f"{name} must be {'nonnegative' if allow_zero else 'positive'}"
        )
    return int(value)


def _runs(values, name):
    """Validate array shapes without copying the full time-by-voxel data."""
    if isinstance(values, np.ndarray) and values.ndim == 2:
        values = [values]
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{name} must be a nonempty list of 2D arrays or a 2D array")
    arrays = []
    for value in values:
        array = np.asarray(value)
        if array.ndim != 2 or not all(array.shape):
            raise ValueError(f"each {name} run must be a nonempty 2D array")
        if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
            raise ValueError(f"{name} must contain real numeric values")
        arrays.append(array)
    if any(array.shape[1] != arrays[0].shape[1] for array in arrays):
        raise ValueError(f"{name} runs must have the same number of columns")
    return arrays


class RestPCA:
    """Estimate a spatial basis from pooled rest runs using scikit-learn PCA.

    Parameters
    ----------
    n_components : int
        Nonnegative number of spatial components to retain.
    block_size : int, default=2048
        Positive voxel block size for computing the total centered variance.
        This does not control scikit-learn's PCA memory use.
    random_state : int, default=0
        Nonnegative seed passed to the randomized PCA solver.

    Attributes
    ----------
    basis_ : ndarray, shape (V, K)
        Leading spatial right singular vectors in voxel-by-component order.
    singular_values_ : ndarray, shape (K,)
        Singular values of the pooled, centered rest data.
    explained_variance_ratio_ : ndarray, shape (K,)
        Each retained component's variance divided by total rest variance.
    mean_ : ndarray, shape (V,)
        Voxel means computed across all pooled rest frames.
    total_variance_ : float
        Total centered sum of squares divided by ``T - 1``.
    n_components_ : int
        Number of retained components.
    solver_ : {'exact', 'randomized', 'empty'}
        Solver actually used; ``exact`` denotes scikit-learn's full SVD.
    n_oversamples_, n_iter_ : int
        Randomized solver settings, or zero for exact/empty decomposition.
    backend_, sklearn_version_ : str
        PCA implementation and installed scikit-learn version for provenance.

    Notes
    -----
    All runs are concatenated into a float64 in-memory matrix and scikit-learn
    centers the pooled data. Inputs of at most 2,000,000 elements use full SVD;
    larger inputs use seeded randomized PCA with 10 oversamples and four power
    iterations. Randomized components are approximate; nearly tied singular
    values can make individual components unstable. An extra component is
    requested when possible to detect degeneracy at the retained cutoff.

    A zero-component fit accepts constant data and returns an empty basis. No
    voxel-by-voxel covariance or orthogonal-complement basis is constructed.
    """

    def __init__(self, n_components: int, block_size=2048, random_state=0):
        self.n_components = _positive_int(n_components, "n_components", allow_zero=True)
        self.block_size = _positive_int(block_size, "block_size")
        self.random_state = _positive_int(random_state, "random_state", allow_zero=True)

    def fit(self, runs):
        """Fit PCA to concatenated resting-state runs.

        Parameters
        ----------
        runs : ndarray or sequence of ndarray
            One ``(T, V)`` matrix or a nonempty sequence of ``(T_i, V)``
            matrices with common voxel ordering and finite real values.

        Returns
        -------
        self : RestPCA
            Fitted PCA wrapper with the basis and variance attributes above.

        Raises
        ------
        ValueError
            If runs are invalid, pooled data have fewer than two frames,
            requested components exceed the centered numerical rank, or the
            centered variance is nonfinite.
        """
        runs = _runs(runs, "rest")
        n_time = sum(run.shape[0] for run in runs)
        n_voxels = runs[0].shape[1]
        if n_time < 2:
            raise ValueError("rest PCA requires at least two pooled samples")
        k = self.n_components
        max_rank = min(n_time - 1, n_voxels)
        if k > max_rank:
            raise ValueError("n_components exceeds the maximum centered rank")

        # Own the pooled float64 array so PCA(copy=False) may center it without
        # modifying any caller-owned runs. This intentionally uses O(T * V)
        # memory in exchange for using scikit-learn's standard implementation.
        pooled = np.empty((n_time, n_voxels), dtype=np.float64)
        offset = 0
        for run in runs:
            pooled[offset : offset + len(run)] = run
            offset += len(run)
        mean = np.empty(n_voxels, dtype=np.float64)
        total_ss = 0.0
        for start in range(0, n_voxels, self.block_size):
            stop = min(start + self.block_size, n_voxels)
            block = pooled[:, start:stop]
            if not np.isfinite(block).all():
                raise ValueError("rest runs must contain only finite values")
            mean[start:stop] = block.mean(axis=0)
            centered = block - mean[start:stop]
            total_ss += np.sum(centered * centered, dtype=np.float64)
        if not np.isfinite(total_ss):
            raise ValueError("rest variance exceeds float64 range")

        if k == 0:
            singular_values = np.empty(0, dtype=np.float64)
            basis = np.empty((n_voxels, 0), dtype=np.float64)
            solver = "empty"
        else:
            if total_ss == 0:
                raise ValueError(
                    "n_components exceeds the numerical rank of centered rest data"
                )
            solver = (
                "exact" if n_time * n_voxels <= _EXACT_MAX_ELEMENTS else "randomized"
            )
            # Inspect the singular value immediately after K when available;
            # otherwise a tied cutoff would go undetected by a truncated PCA.
            requested = min(k + 1, n_time, n_voxels)
            pca = PCA(
                n_components=requested,
                svd_solver="full" if solver == "exact" else "randomized",
                copy=False,
                random_state=self.random_state,
                n_oversamples=10,
                iterated_power=4,
                power_iteration_normalizer="QR",
            ).fit(pooled)
            all_singular_values = pca.singular_values_
            singular_values = all_singular_values[:k].copy()
            basis = pca.components_[:k].T.copy()
            tolerance = (
                np.finfo(np.float64).eps
                * max(n_time, n_voxels)
                * all_singular_values[0]
            )
            if singular_values[-1] <= tolerance:
                raise ValueError(
                    "n_components exceeds the numerical rank of centered rest data"
                )
            if k < len(all_singular_values) and np.isclose(
                all_singular_values[k - 1], all_singular_values[k], rtol=1e-8, atol=0
            ):
                warnings.warn(
                    "PCA cutoff splits a degenerate singular subspace", RuntimeWarning
                )
            # Deterministic sign convention; does not resolve degenerate rotations.
            signs = np.sign(basis[np.argmax(np.abs(basis), axis=0), np.arange(k)])
            basis *= signs

        self.basis_ = basis
        self.singular_values_ = singular_values.copy()
        self.explained_variance_ratio_ = (
            singular_values**2 / total_ss if k else np.empty(0)
        )
        self.mean_ = mean
        self.total_variance_ = total_ss / (n_time - 1)
        self.n_components_ = k
        self.solver_ = solver
        self.n_oversamples_ = 10 if solver == "randomized" else 0
        self.n_iter_ = 4 if solver == "randomized" else 0
        self.backend_ = "sklearn.decomposition.PCA"
        self.sklearn_version_ = sklearn.__version__
        return self
