"""Principal angles and vectors under a sparse spatial graph metric.

The metric is ``W = (I + laplacian_weight * L)^-1``, where ``L`` is the
unnormalized Laplacian of a symmetric, binary k-nearest-neighbor graph.  Only
sparse linear solves and small component-space matrices are used; neither W
nor a dense voxel-by-voxel Laplacian is constructed.
"""

from dataclasses import dataclass
from numbers import Real

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree  # type: ignore[attr-defined]


@dataclass(frozen=True)
class SubspaceComparison:
    """Principal angles and paired vectors, ordered from smallest angle.

    Attributes
    ----------
    angles : numpy.ndarray, shape (min(rank_a, rank_b),)
        Principal angles in radians. Smaller angles indicate more similar
        directions between the two subspaces; zero means a shared direction
        and values near ``pi / 2`` indicate near-orthogonality.
    cosines : numpy.ndarray, shape (min(rank_a, rank_b),)
        Cosines of ``angles``, clipped to ``[0, 1]``. These are convenient
        similarity scores, but should be interpreted with the same metric and
        preprocessing used for the comparison.
    dimension_cosines : numpy.ndarray, shape (n_dimensions_a, n_dimensions_b)
        Signed Tucker congruence coefficients between the original input
        columns, in their original order. Unlike ``cosines``, these values
        depend on the chosen bases and are not invariant to rotations within
        either subspace. Values near ``1`` or ``-1`` indicate similarly shaped
        dimensions up to sign; values near zero indicate little pairwise
        similarity. Entries are ``NaN`` for dimensions with zero norm after
        constant-mode removal.
    vectors_a, vectors_b : numpy.ndarray, shape (n_locations, min(rank_a, rank_b))
        Paired principal vectors in the original spatial coordinates. Column
        ``j`` in each array corresponds to ``angles[j]`` and ``cosines[j]``;
        each set is W-orthonormal. Their signs are arbitrary, so compare
        absolute values or spatial patterns up to sign.
    task_residual_basis : numpy.ndarray, shape (n_locations, task_residual_rank)
        W-orthonormal SVD basis for the part of subspace A orthogonal to
        subspace B. Its columns are ordered by decreasing residual singular
        value and are empty when A is contained in B.
    task_residual_singular_values : numpy.ndarray, shape (task_residual_rank,)
        Singular values of the task residual after projection away from B.
        Values near zero indicate task directions explained by B; the retained
        values pass ``singular_value_threshold``.
    task_residual_rank : int
        Number of retained task-specific residual dimensions.
    rank_a, rank_b : int
        Numerical ranks of the input subspaces after dependent or zero
        columns are removed, and after constant-mode removal if requested.
        The result contains only ``min(rank_a, rank_b)`` pairs.
    n_graph_components : int
        Number of connected components in the symmetric k-nearest-neighbor
        graph used to define the metric. When ``remove_constant=True``, one
        constant mode per component is projected out.

    ``angles`` are in radians, and ``cosines`` are their cosines. The columns
    of ``vectors_a`` and ``vectors_b`` are the corresponding vectors in the
    original spatial coordinates, orthonormal under W. Their cross-inner
    products under W form ``diag(cosines)``. If constant modes were removed,
    the vectors instead lie in the *projected* input subspaces.

    The number of pairs is ``min(rank_a, rank_b)``. Ranks are numerical ranks
    after projecting out constant modes, if requested. ``n_graph_components``
    reports the number of connected components in the neighborhood graph.
    Individual vectors are sign-ambiguous and may rotate when angles coincide.
    """

    angles: np.ndarray
    cosines: np.ndarray
    dimension_cosines: np.ndarray
    vectors_a: np.ndarray
    vectors_b: np.ndarray
    rank_a: int
    rank_b: int
    task_residual_basis: np.ndarray
    task_residual_singular_values: np.ndarray
    task_residual_rank: int
    n_graph_components: int


def graph_laplacian(coordinates, n_neighbors: int = 6):
    """Construct an unnormalized sparse k-nearest-neighbor graph Laplacian.

    Parameters
    ----------
    coordinates : array-like, shape (n_locations, n_coordinate_dimensions)
        Finite spatial coordinates in the same row order as the subspaces.
        Euclidean distance determines neighbors; supply physical coordinates
        when spacing is anisotropic. Distances choose edges, but all edges
        have weight one. kNN can bridge gaps or disconnected anatomical
        regions, so callers should inspect the graph for their application.
    n_neighbors : int, default=6
        Number of other locations selected per location. The undirected graph
        is the union of directed neighbor choices, so degrees can exceed k.

    Returns
    -------
    scipy.sparse.csr_matrix
        Symmetric positive semidefinite matrix ``D - adjacency``. Equal
        distances can lead to implementation-dependent neighbor choices.
    """
    coords = np.asarray(coordinates)
    if (
        coords.ndim != 2
        or coords.shape[0] < 2
        or coords.shape[1] == 0
        or not np.issubdtype(coords.dtype, np.number)
        or np.iscomplexobj(coords)
    ):
        raise ValueError("coordinates must be a real (n_locations, n_dimensions) array")
    coords = np.asarray(coords, dtype=np.float64)
    if not np.isfinite(coords).all():
        raise ValueError("coordinates must contain only finite values")
    if (
        isinstance(n_neighbors, (bool, np.bool_))
        or not isinstance(n_neighbors, (int, np.integer))
        or not 1 <= n_neighbors < len(coords)
    ):
        raise ValueError("n_neighbors must be an integer between 1 and n_locations - 1")

    # With coincident coordinates, a query need not include its own index.
    # Sort self-indices last before taking exactly k other locations.
    _, indices = cKDTree(coords).query(coords, k=n_neighbors + 1)
    rows = np.arange(len(coords))[:, None]
    order = np.argsort(indices == rows, axis=1, kind="stable")
    neighbors = np.take_along_axis(indices, order[:, :n_neighbors], axis=1)
    adjacency = sparse.csr_matrix(
        (
            np.ones(neighbors.size),
            (np.repeat(rows[:, 0], n_neighbors), neighbors.ravel()),
        ),
        shape=(len(coords), len(coords)),
    )
    adjacency = adjacency.maximum(adjacency.T).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    return (sparse.diags(degree, format="csr") - adjacency).tocsr()


def _validated_array(values, name, n_locations):
    array = np.asarray(values)
    if (
        array.ndim != 2
        or array.shape[0] != n_locations
        or array.shape[1] == 0
        or not np.issubdtype(array.dtype, np.number)
        or np.iscomplexobj(array)
    ):
        raise ValueError(f"{name} must be a real (n_locations, n_vectors) array")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _project_constant_modes(array, labels, n_components):
    counts = np.bincount(labels, minlength=n_components)
    means = np.column_stack(
        [
            np.bincount(labels, weights=array[:, column], minlength=n_components)
            / counts
            for column in range(array.shape[1])
        ]
    )
    return array - means[labels]


def _orthonormal_basis(values, name, labels, n_components, remove_constant):
    array = _validated_array(values, name, len(labels))

    # Column scaling does not change the span, and avoids making rank depend
    # on arbitrary differences in the magnitude of input components.
    scales = np.max(np.abs(array), axis=0)
    nonzero = scales > 0
    if not np.any(nonzero):
        raise ValueError(f"{name} has zero numerical rank")
    normalized = array[:, nonzero] / scales[nonzero]
    normalized /= np.linalg.norm(normalized, axis=0)
    basis, singular, _ = linalg.svd(normalized, full_matrices=False)
    tol = np.finfo(float).eps * max(normalized.shape) * singular[0]
    basis = basis[:, singular > tol]

    if remove_constant:
        # Null(L) consists of one constant per connected graph component.
        basis = _project_constant_modes(basis, labels, n_components)
        basis, singular, _ = linalg.svd(basis, full_matrices=False)
        # The input basis had unit singular values, so compare to that scale:
        # otherwise roundoff after removing a pure constant appears nonzero.
        tol = np.finfo(float).eps * max(array.shape)
        basis = basis[:, singular > tol]
    if basis.shape[1] == 0:
        raise ValueError(f"{name} has zero numerical rank after constant-mode removal")
    return basis


def _metric_solve(laplacian, weight, basis, rtol, maxiter):
    if weight == 0:
        return basis.copy()
    system = sparse.eye(laplacian.shape[0], format="csr") + weight * laplacian
    inverse_diagonal = 1.0 / system.diagonal()
    preconditioner = sparse.diags(inverse_diagonal, format="csr")
    result = np.empty_like(basis)
    for j in range(basis.shape[1]):
        result[:, j], info = cg(
            system, basis[:, j], M=preconditioner, rtol=rtol, atol=0.0, maxiter=maxiter
        )
        if info != 0:
            raise RuntimeError(
                f"inverse-Laplacian conjugate gradient did not converge (info={info}); "
                "increase maxiter or reduce laplacian_weight"
            )
    return result


def _metric_cholesky(basis, weighted_basis):
    gram = basis.T @ weighted_basis
    gram = (gram + gram.T) / 2
    eigenvalues = linalg.eigvalsh(gram)
    if eigenvalues[0] <= np.finfo(float).eps * len(eigenvalues) * eigenvalues[-1]:
        raise ValueError(
            "weighted subspace is numerically rank deficient; reduce laplacian_weight"
        )
    return linalg.cholesky(gram, lower=False)


def _varimax(values, maxiter=1000, tol=1e-8):
    """Rotate columns toward a sparse spatial varimax solution."""
    n_locations, n_vectors = values.shape
    if n_vectors < 2:
        return values
    rotation = np.eye(n_vectors)
    objective = 0.0
    for _ in range(maxiter):
        rotated = values @ rotation
        squared = rotated**2
        gradient = values.T @ (
            rotated**3 - rotated @ np.diag(np.sum(squared, axis=0) / n_locations)
        )
        left, _, right = linalg.svd(gradient, full_matrices=False)
        next_rotation = left @ right
        next_rotated = values @ next_rotation
        next_squared = next_rotated**2
        next_objective = (
            np.sum(next_rotated**4)
            - np.sum(np.sum(next_squared, axis=0) ** 2) / n_locations
        )
        if next_objective - objective <= tol * max(1.0, abs(objective)):
            return next_rotated
        rotation = next_rotation
        objective = next_objective
    return values @ rotation


def compare_subspaces(
    subspace_a,
    subspace_b,
    coordinates,
    *,
    n_neighbors: int = 6,
    laplacian_weight: float = 0.0,
    remove_constant: bool = False,
    rtol: float = 1e-10,
    maxiter: int | None = None,
    singular_value_threshold: float | None = None,
    verbose: bool = False,
    varimax: bool = False,
) -> SubspaceComparison:
    """Compare two spatial subspaces with an inverse-Laplacian inner product.

    Parameters
    ----------
    subspace_a, subspace_b : array-like, shapes (n_locations, k_a), (n_locations, k_b)
        Columns span the two subspaces. Row order must match ``coordinates``
        and be identical between inputs. Their ranks may differ. Zero or
        dependent columns are discarded using a numerical rank threshold.
    coordinates : array-like, shape (n_locations, n_coordinate_dimensions)
        Locations used to construct the sparse graph; see ``graph_laplacian``.
    n_neighbors : int, default=6
        Number of neighbors selected for each location before symmetrization.
    laplacian_weight : float, default=0
        Nonnegative multiplier alpha in ``W = (I + alpha L)^-1``. Zero gives
        ordinary Euclidean angles. Larger alpha favors smooth graph modes;
        alpha is graph-dependent, not a physical smoothing width.
    remove_constant : bool, default=False
        Project each subspace away from the graph Laplacian's null space: one
        spatial constant per connected component. This changes the subspaces;
        returned vectors belong to the projected rather than original spans.
    rtol : float, default=1e-10
        Relative residual tolerance for each conjugate-gradient solve.
    maxiter : int or None, default=None
        Maximum CG iterations per vector; None uses SciPy's default.
    singular_value_threshold : float or None, default=None
        Absolute cutoff for singular values of the task residual after
        projecting away from subspace B. Values below the cutoff are removed.
        ``None`` uses ``eps * max(n_locations, rank_a) * s_max``, where ``s_max``
        is the largest residual singular value.
    verbose : bool, default=False
        If true, print a concise summary of the graph, retained ranks, and
        task-residual rank. Numerical results are unchanged.
    varimax : bool, default=False
        If true, apply an orthogonal varimax rotation to the retained
        task-residual basis. The basis remains W-orthonormal and spans the
        same task-specific residual subspace, but its columns are no longer
        ordered by the residual singular values.

    Returns
    -------
    SubspaceComparison
        Angles in radians, cosines, paired spatial vectors and numerical ranks.

    Raises
    ------
    ValueError
        Invalid inputs, a zero-rank subspace, or numerical rank loss in the
        weighted metric. Try reducing the weight if the metric is ill-conditioned.
    RuntimeError
        A sparse conjugate-gradient solve failed to converge.

    Notes
    -----
    Sparse CG applies W directly to the bases, not W squared. Weighted Gram
    matrices and their Cholesky factors provide metric-orthonormal bases;
    no matrix square root, dense inverse, or dense graph matrix is needed.
    """
    if isinstance(laplacian_weight, (bool, np.bool_)) or not isinstance(
        laplacian_weight, Real
    ):
        raise ValueError("laplacian_weight must be finite and nonnegative")
    weight = float(laplacian_weight)
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("laplacian_weight must be finite and nonnegative")
    if not isinstance(remove_constant, (bool, np.bool_)):
        raise ValueError("remove_constant must be a boolean")
    if isinstance(rtol, (bool, np.bool_)) or not isinstance(rtol, Real):
        raise ValueError("rtol must be finite and strictly between 0 and 1")
    rtol = float(rtol)
    if not np.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError("rtol must be finite and strictly between 0 and 1")
    if maxiter is not None and (
        isinstance(maxiter, (bool, np.bool_))
        or not isinstance(maxiter, (int, np.integer))
        or maxiter < 1
    ):
        raise ValueError("maxiter must be a positive integer or None")
    if singular_value_threshold is not None and (
        isinstance(singular_value_threshold, (bool, np.bool_))
        or not isinstance(singular_value_threshold, Real)
    ):
        raise ValueError("singular_value_threshold must be finite and nonnegative")
    if singular_value_threshold is not None:
        singular_value_threshold = float(singular_value_threshold)
        if not np.isfinite(singular_value_threshold) or singular_value_threshold < 0:
            raise ValueError("singular_value_threshold must be finite and nonnegative")
    if not isinstance(verbose, (bool, np.bool_)):
        raise ValueError("verbose must be a boolean")
    if not isinstance(varimax, (bool, np.bool_)):
        raise ValueError("varimax must be a boolean")

    laplacian = graph_laplacian(coordinates, n_neighbors)
    n_components, labels = connected_components(laplacian, directed=False)
    dimensions_a = _validated_array(subspace_a, "subspace_a", len(labels))
    dimensions_b = _validated_array(subspace_b, "subspace_b", len(labels))
    if remove_constant:
        dimensions_a = _project_constant_modes(dimensions_a, labels, n_components)
        dimensions_b = _project_constant_modes(dimensions_b, labels, n_components)
    a = _orthonormal_basis(
        subspace_a, "subspace_a", labels, n_components, remove_constant
    )
    b = _orthonormal_basis(
        subspace_b, "subspace_b", labels, n_components, remove_constant
    )
    weighted = _metric_solve(
        laplacian,
        weight,
        np.column_stack((a, b, dimensions_a, dimensions_b)),
        rtol,
        maxiter,
    )
    wa = weighted[:, : a.shape[1]]
    wb = weighted[:, a.shape[1] : a.shape[1] + b.shape[1]]
    offset = a.shape[1] + b.shape[1]
    weighted_dimensions_a = weighted[:, offset : offset + dimensions_a.shape[1]]
    weighted_dimensions_b = weighted[:, offset + dimensions_a.shape[1] :]
    ra, rb = _metric_cholesky(a, wa), _metric_cholesky(b, wb)

    dimension_gram = dimensions_a.T @ weighted_dimensions_b
    dimension_norms_a = np.sqrt(
        np.maximum(np.sum(dimensions_a * weighted_dimensions_a, axis=0), 0)
    )
    dimension_norms_b = np.sqrt(
        np.maximum(np.sum(dimensions_b * weighted_dimensions_b, axis=0), 0)
    )
    denominator = dimension_norms_a[:, None] * dimension_norms_b[None, :]
    dimension_cosines = np.full_like(dimension_gram, np.nan, dtype=np.float64)
    np.divide(dimension_gram, denominator, out=dimension_cosines, where=denominator > 0)

    # Project the W-orthonormal task basis away from the W-orthonormal B basis.
    # The residual Gram eigenvalues are the squared singular values of this
    # projection, so the resulting vectors remain W-orthonormal.
    task_basis = linalg.solve_triangular(ra, np.eye(a.shape[1]))
    rest_basis = linalg.solve_triangular(rb, np.eye(b.shape[1]))
    task_basis = a @ task_basis
    rest_basis = b @ rest_basis
    weighted_task_basis = wa @ linalg.solve_triangular(ra, np.eye(a.shape[1]))
    projection_coefficients = rest_basis.T @ weighted_task_basis
    task_residual = task_basis - rest_basis @ projection_coefficients
    residual_gram = task_residual.T @ weighted_task_basis
    residual_gram = (residual_gram + residual_gram.T) / 2
    residual_eigenvalues, residual_rotation = linalg.eigh(residual_gram)
    residual_singular_values = np.sqrt(np.maximum(residual_eigenvalues, 0))[::-1]
    residual_rotation = residual_rotation[:, ::-1]
    threshold = singular_value_threshold
    if residual_singular_values.size:
        if threshold is None:
            threshold = (
                np.finfo(float).eps
                * max(len(labels), a.shape[1])
                * residual_singular_values[0]
            )
        retained = residual_singular_values > threshold
    else:
        threshold = 0.0 if threshold is None else threshold
        retained = np.zeros(0, dtype=bool)
    task_residual_singular_values = residual_singular_values[retained]
    if task_residual_singular_values.size:
        task_residual_basis = (
            task_residual
            @ residual_rotation[:, retained]
            / task_residual_singular_values
        )
    else:
        task_residual_basis = np.empty((a.shape[0], 0))
    if varimax:
        task_residual_basis = _varimax(task_residual_basis)

    if verbose:
        print(
            "subspace comparison: "
            f"locations={len(labels)}, graph_components={n_components}, "
            f"rank_a={a.shape[1]}, rank_b={b.shape[1]}, "
            f"task_residual_rank={task_residual_singular_values.size}, "
            f"singular_value_threshold={threshold:g}"
        )

    # Q_a.T Q_b = R_a^-T A.T W B R_b^-1, without forming W^(1/2).
    cross = (a.T @ wb + wa.T @ b) / 2
    cross = linalg.solve_triangular(ra.T, cross, lower=True)
    cross = linalg.solve_triangular(rb.T, cross.T, lower=True).T
    u, cosines, vt = linalg.svd(cross, full_matrices=False)
    cosines = np.clip(cosines, 0.0, 1.0)
    vectors_a = a @ linalg.solve_triangular(ra, u)
    vectors_b = b @ linalg.solve_triangular(rb, vt.T)
    return SubspaceComparison(
        angles=np.arccos(cosines),
        cosines=cosines,
        dimension_cosines=dimension_cosines,
        vectors_a=vectors_a,
        vectors_b=vectors_b,
        rank_a=a.shape[1],
        rank_b=b.shape[1],
        task_residual_basis=task_residual_basis,
        task_residual_singular_values=task_residual_singular_values,
        task_residual_rank=task_residual_singular_values.size,
        n_graph_components=n_components,
    )
