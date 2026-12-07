"""
Spline basis for modeling task-evoked hemodynamic response functions.
"""

from typing import Literal

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from formulaic import model_matrix
from scipy.interpolate import CubicSpline, interp1d
from scipy.linalg import null_space
from scipy.signal import fftconvolve


def build_smoothness_matrix(
    basis: np.ndarray,
    times: np.ndarray,
    scales: np.ndarray,
    duration_sec: float | None = None,
) -> np.ndarray:
    """Approximate integrated response curvature for ordered condition blocks.

    Interpolate the sampled, possibly constrained, basis with a cubic spline
    and integrate products of its second derivatives using two-point Gaussian
    quadrature on each sample interval. The result approximates the curvature
    of the original spline; its accuracy depends on the basis sampling grid.

    Each block is divided by the squared condition design divisor, so the
    penalty measures curvature of the response in raw-design units. The block
    ordering must match the design's condition-major, basis-minor ordering.
    ``duration_sec`` limits integration to [times[0], duration_sec].
    """
    basis = np.asarray(basis, dtype=float)
    times = np.asarray(times, dtype=float)
    scales = np.asarray(scales, dtype=float)
    if (
        basis.ndim != 2
        or basis.shape[1] == 0
        or times.ndim != 1
        or times.size < 3
        or basis.shape[0] != times.size
        or not np.isfinite(basis).all()
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError(
            "basis and times must be finite, aligned, and strictly increasing with at least three samples"
        )
    if (
        scales.ndim != 1
        or scales.size == 0
        or not np.isfinite(scales).all()
        or np.any(scales <= 0)
    ):
        raise ValueError("scales must be a nonempty vector of positive finite values")
    end = times[-1] if duration_sec is None else float(duration_sec)
    if not np.isfinite(end) or end <= times[0] or end > times[-1]:
        raise ValueError("integration duration must lie within the basis sample range")
    left = times[:-1][times[:-1] < end]
    right = np.minimum(times[1:][: left.size], end)
    midpoint = (left + right) / 2
    halfwidth = (right - left) / 2
    offsets = halfwidth / np.sqrt(3.0)
    spline = CubicSpline(times, basis, axis=0)
    curvature = np.concatenate(
        (spline(midpoint - offsets, 2), spline(midpoint + offsets, 2))
    )
    weights = np.concatenate((halfwidth, halfwidth))
    block = curvature.T @ (weights[:, None] * curvature)
    n_basis = basis.shape[1]
    result = np.zeros((scales.size * n_basis, scales.size * n_basis))
    for i, scale in enumerate(scales):
        sl = slice(i * n_basis, (i + 1) * n_basis)
        result[sl, sl] = block / scale**2
    return result


class HRFBasis:
    """
    Spline basis for modeling task-evoked hemodynamic response functions.

    The basis is defined over post-stimulus time in seconds and is applied
    by convolving task regressors with spline basis functions.

    Parameters
    ----------
    duration_sec : float
        Duration of the HRF response window.

    zero_at_onset : bool
        Constrain the spline space such that any linear combination of basis functions evaluates to zero
        at the minimum bound of the response window.

    knots_per_sec : float
        Approximate density of spline basis functions. This is used to determine the number of knots for the spline basis functions.

    knot_spacing : {"uniform", "geometric"}
        Strategy for distributing knots over the response window before any
        basis-type-specific adjustment.

    geometric_alpha : float
        Controls concentration of knots near stimulus onset.
        Larger values place more knots early in the HRF.

    basis_type : {"bs", "cr"}
        B-spline or cubic regression spline. For ``bs``, the knot sequence
        includes the response-window endpoints. For ``cr``, Formulaic expects
        only the interior knots, so the endpoints are treated as boundaries and
        omitted from the knot list passed to ``cr()``.

    Usage:
        >>> hrf_basis = HRFBasis(duration_sec=30.0, knot_spacing="geometric", basis_type="cr")
        >>> hrf_basis.create()
        >>> design_matrix = hrf_basis.project(task_regressor, tr=2.0)
    """

    def __init__(
        self,
        duration_sec: float,
        zero_at_onset: bool = True,
        knots_per_sec: float = 0.5,
        knot_spacing: Literal["uniform", "geometric"] = "uniform",
        geometric_alpha: float = 2.0,
        basis_type: Literal["bs", "cr"] = "cr",
    ):

        if basis_type not in ("bs", "cr"):
            raise ValueError("basis_type must be 'bs' or 'cr'")

        if knot_spacing not in ("uniform", "geometric"):
            raise ValueError("knot_spacing must be 'uniform' or 'geometric'")

        self.duration_sec = duration_sec
        self.knots_per_sec = knots_per_sec
        self.zero_at_onset = zero_at_onset
        self.knot_spacing = knot_spacing
        self.geometric_alpha = geometric_alpha
        self.basis_type = basis_type

    def _create_knots(self):

        # Get number of basis functions based on duration and knots per second.
        n_basis = max(3, int(np.ceil(self.duration_sec * self.knots_per_sec)))

        # Create knots for spline basis functions.
        if self.knot_spacing == "uniform":
            knots = np.linspace(0, self.duration_sec, n_basis)

        else:
            # Create knots with geometric spacing to concentrate basis functions near stimulus onset.
            x = np.linspace(0, 1, n_basis)
            knots = (
                self.duration_sec
                * (np.exp(self.geometric_alpha * x) - 1)
                / (np.exp(self.geometric_alpha) - 1)
            )

        # Formulaic's cr() expects inner knots only; bs() accepts the full knot sequence.
        if self.basis_type == "cr" and len(knots) > 2:
            knots = knots[1:-1]

        self.knots = knots

        return knots

    def create(self, dt: float = 0.1, extrapolation: str = "extend"):
        """
        Create the spline basis functions over the specified duration.

        Parameters
        ----------
        dt : float, default=0.1
            Time step for sampling the basis functions in seconds.
        extrapolation : str, default="extend"
            Extrapolation method for the spline basis functions, options
            specified in the formulaic documentation. Default is "extend" to
            allow evaluation of the basis functions at the minimum and maximum bounds of the response window.
        """

        self.dt = dt
        self.extrapolation = extrapolation

        if (
            not np.isfinite(dt)
            or dt <= 0
            or not np.isfinite(self.duration_sec)
            or self.duration_sec <= 0
        ):
            raise ValueError("dt and duration_sec must be positive and finite")
        n_steps = int(np.ceil(np.nextafter(self.duration_sec / dt, -np.inf)))
        self.times = np.arange(n_steps + 1) * dt

        knots = self._create_knots()

        self.basis = np.asarray(
            model_matrix(
                f"{self.basis_type}(x, knots=({','.join(map(str, knots))}), extrapolation='{self.extrapolation}') - 1",
                pd.DataFrame({"x": self.times}),
            )
        )

        # create a costrained basis such that any linear combination of basis functions
        #  evaluates to zero at the minimum bound of the response window
        if self.zero_at_onset:
            self.basis = self._apply_zero_constraint(self.basis)

        self._n_basis = self.basis.shape[1]

        return self

    def project(self, X, tr: float, fill_value: float = 0) -> np.ndarray:
        """
        Project a stimulus time course onto the spline basis functions.

        Parameters
        ----------
        X : np.ndarray
            One-dimensional stimulus time course with shape (n_timepoints,).
        tr : float
            Repetition time of the fMRI acquisition in seconds.
        fill_value : float, default=0
            Value used to fill samples before the start of the time series.
        """

        if not hasattr(self, "basis"):
            raise RuntimeError("Call create() before project().")

        # HRF lag grid (seconds)
        hrf_times = self.times

        # interpolate basis onto TR grid
        interp = interp1d(
            hrf_times,
            self.basis,
            axis=0,
            bounds_error=False,
            fill_value=0,
        )

        basis_tr = interp(np.arange(0, self.duration_sec + tr, tr))

        # build lag matrix using TR-based lags
        lags = np.arange(basis_tr.shape[0])

        lag_matrix = lag_mat(X, lags, fill_val=fill_value)

        return lag_matrix @ basis_tr

    def plot(self, ax=None, labels: list[str] | None = None):
        """
        Plot the spline basis functions as line plots.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axis to plot on. If omitted, a new figure and axis are created.
        labels : list[str], optional
            Custom labels for the basis functions.

        Returns
        -------
        ax : matplotlib.axes.Axes
            The axis containing the plot.
        """

        if not hasattr(self, "basis"):
            raise RuntimeError("Call create() before plot().")

        if ax is None:
            _, ax = plt.subplots()

        n_basis = self.basis.shape[1]
        if labels is None:
            labels = [f"basis {i + 1}" for i in range(n_basis)]
        elif len(labels) != n_basis:
            raise ValueError("labels must match the number of basis functions.")

        cmap = mpl.colormaps["tab20"].resampled(n_basis)  # type: ignore

        for i in range(n_basis):
            ax.plot(self.times, self.basis[:, i], color=cmap(i), label=labels[i])

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Basis value")
        ax.set_title("HRF spline basis")
        ax.legend(frameon=False)

        return ax

    def _apply_zero_constraint(self, basis: np.ndarray) -> np.ndarray:
        """
        Apply a zero-at-onset constraint to the spline basis functions via
        null space projection.
        """
        constraint = basis[0:1, :]

        N = null_space(constraint)

        return basis @ N


def lag_mat(
    X: np.ndarray,
    lags: np.ndarray,
    fill_val: float = 0.0,
) -> np.ndarray:
    """
    Create a positive-lagged design matrix from a stimulus time course.

    Parameters
    ----------
    X : np.ndarray
        One-dimensional stimulus time course with shape (n_timepoints,).

    lags : np.ndarray
        Positive integer lags (in TRs). Lag 0 corresponds to the original
        time course.

    fill_val : float, default=0.0
        Value used to fill samples before the start of the time series.

    Returns
    -------
    lagged : np.ndarray
        Lag matrix with shape (n_timepoints, n_lags).

        Column j contains X shifted by lags[j] TRs:

            lagged[t, j] = X[t - lags[j]]

    Notes
    -----
    This function is intended for distributed lag / HRF basis modeling,
    where each column represents the stimulus history at a different
    post-stimulus delay.
    """

    X = np.asarray(X)

    if X.ndim != 1:
        raise ValueError("X must be a one-dimensional array.")

    lags = np.asarray(lags)

    if np.any(lags < 0):
        raise ValueError("Only positive lags are allowed.")

    if not np.all(lags.astype(int) == lags):
        raise ValueError("lags must contain integer TR offsets.")

    lags = lags.astype(int)

    n_time = X.shape[0]

    lagged = np.full(
        (n_time, len(lags)),
        fill_val,
        dtype=float,
    )

    for i, lag in enumerate(lags):
        if lag == 0:
            lagged[:, i] = X

        else:
            lagged[lag:, i] = X[:-lag]

    return lagged


def convolve_event_with_basis(
    event_df: pd.DataFrame,
    tr: float,
    n_frames: int,
    basis: HRFBasis,
    slicetime_ref: float = 0.5,
    cols_to_keep: list[str] | None = None,
    regressor_type: Literal["duration", "onset"] = "duration",
) -> tuple[np.ndarray, list[str]]:
    """
    Convolve a stimulus time course with an HRF basis. Takes a BIDS-formatted
    event dataframe with columns ["onset", "duration", "trial_type"] and returns a
    time-by-basis design matrix.

    Parameters
    ----------
    event_df : pd.DataFrame
        DataFrame containing event information with columns ["onset", "duration", "trial_type"].

    tr : float
        fMRI repetition time in seconds.

    n_frames : int
        Number of time points in the fMRI time series.

    basis : HRFBasis
        HRF basis object.

    slicetime_ref : float, default=0.5
        Fraction of a TR (0 to 1) at which each volume is considered sampled; frame i is
        placed at (i + slicetime_ref) * tr seconds. Use 0.5 for data slice-time corrected to
        the middle of the TR (fMRIPrep default).
    cols_to_keep : list[str] or None, default=None
        List of columns to keep from the event dataframe. If None, all columns are kept.
    regressor_type : {"duration", "onset"}, default="duration"
        Use full-duration boxcars or unit-area impulses at event onsets.
        In duration mode, zero-duration events retain the historical one-sample
        boxcar convention, with area ``basis.dt``. Amplitudes are not used.

    Returns
    -------
    convolved : tuple[np.ndarray, list[str]]
        Time-by-basis design matrix and list of condition names ({label}_knot_{i}).
    """
    # enure basis is created
    if not hasattr(basis, "basis"):
        raise RuntimeError("Call basis.create() before convolve_event_with_basis().")
    if regressor_type not in ("duration", "onset"):
        raise ValueError("regressor_type must be 'duration' or 'onset'")
    available = sorted(event_df["trial_type"].unique().tolist())
    if cols_to_keep is None:
        trial_names = available
    else:
        missing = [c for c in cols_to_keep if c not in available]
        if missing:
            raise KeyError(
                f"Conditions {missing} not present in event_df. "
                f"Available conditions: {available}."
            )
        trial_names = list(cols_to_keep)

    # Frame i is sampled at (i + slicetime_ref) * tr seconds.
    frametimes = (np.arange(n_frames) + slicetime_ref) * tr
    dt = basis.dt
    frame_idx = np.rint(frametimes / dt).astype(int)
    n_hr = frame_idx[-1] + 1

    # loop through each trial type and convolve with basis
    convolved_list = []
    labels_list = []
    for trial_type in trial_names:
        cond_events = event_df[event_df["trial_type"] == trial_type]
        # Build the stimulus at the basis resolution so events shorter than a TR
        # (or off the TR grid) are not lost to aliasing.
        onset_idx = np.rint(cond_events["onset"].to_numpy() / dt).astype(int)
        if regressor_type == "onset":
            # Pad for pre-scan onsets whose response extends into the scan.
            n_pre = min(max(0, -int(onset_idx.min())), basis.basis.shape[0] - 1)
            stimulus = np.zeros(n_hr + n_pre)
            indices = onset_idx + n_pre
            valid = (indices >= 0) & (indices < stimulus.size)
            np.add.at(stimulus, indices[valid], 1.0 / dt)
            sample_idx = frame_idx + n_pre
        else:
            offset_idx = np.rint(
                (cond_events["onset"] + cond_events["duration"]).to_numpy() / dt
            ).astype(int)
            # Zero-duration events retain a one-sample boxcar.
            offset_idx = np.maximum(offset_idx, onset_idx + 1)
            steps = np.zeros(n_hr + 1)
            np.add.at(steps, np.clip(onset_idx, 0, n_hr), 1.0)
            np.add.at(steps, np.clip(offset_idx, 0, n_hr), -1.0)
            stimulus = np.cumsum(steps)[:n_hr]
            sample_idx = frame_idx

        convolved = (
            np.column_stack(
                [
                    fftconvolve(stimulus, basis.basis[:, k])[: stimulus.size]
                    for k in range(basis.basis.shape[1])
                ]
            )[sample_idx]
            * dt
        )
        convolved_list.append(convolved)
        labels_list.extend(
            [f"{trial_type}_knot_{i}" for i in range(convolved.shape[1])]
        )

    # horizontally stack convolved regressors
    convolved_stacked = np.hstack(convolved_list)
    return convolved_stacked, labels_list
