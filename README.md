# Task-latent response regression

## Event parameterization

`main.py`, `main_xy_pls.py`, and `tune_lambda.py` accept
`--regressor-type duration` (the default) or `--regressor-type onset`. Duration
mode convolves the recorded
full-duration boxcars with the spline basis; zero-duration events retain the
original one-sample boxcar, with area equal to the basis sampling interval.
Onset mode ignores event durations and uses unit-area impulses, including for
repeated onsets. The regressor type is stored in the score parameters, saved
model, or tuning report provenance. Use distinct output paths when comparing
fits to avoid overwrites.

Saved condition response curves represent the fitted unit-input kernel in
duration mode, and the onset-locked response in onset mode. They are not
automatically comparable across the two modes or across different block
durations. Onset-mode responses are limited to the basis window (30 seconds in
the CLI scripts), so longer blocks may need a longer window to capture offset
responses. `tune_xy_pls.py` currently uses duration regressors only.

## Temporal smoothing

The nuclear-norm regressors optionally penalize the integrated squared second
derivative of each reconstructed condition response. This is a quadratic spline
roughness penalty, not a change to the existing cubic regression spline basis
or a classic B-spline coefficient-difference P-spline. The curvature matrix is
computed from a cubic interpolant of the sampled, onset-constrained basis;
its accuracy depends on the basis sampling interval. Condition blocks are
scaled so that the penalty applies to responses in raw-design units.

The strength `--lambda-smooth` (also `--lambda_smooth`) defaults to zero. Tune
it jointly with the nuclear and L2 penalties using the same whole-run folds,
including zero as a baseline. Its numerical scale depends on the basis and
condition scales, so explore a broad grid and inspect fitted curves as well as
held-out R². For example:

```sh
python tune_lambda.py -s 01 -d language \
	--lambda-nuclear 100 150 200 --lambda-l2 0.001 0.01 \
	--lambda-smooth 0 1 100 10000 --out outputs/language/sub-01/smooth_sweep.pkl
```

These smoothing values are illustrative, not calibrated defaults. Apply the
selected value to `main.py` with `--lambda-smooth VALUE`. The saved scores and
model record the strength. During tuning, each condition's design scale is
calculated **only from training runs** and applied to both partitions; the
full-data fit computes its own scales. Consequently, results are not directly
comparable to older sweeps that normalized using all runs before splitting.
Folds without usable training coverage or with zero training scales are skipped
and reported. Smoothing does not force the response to zero at the end of the
window, and a large penalty can slow solver convergence.

Use the same regressor type for tuning and the full-data fit. Note that
`tune_lambda.py` currently uses 0.25 knots per second, whereas `main.py` uses
0.5; their basis dimensions and penalty scales therefore differ.

## Simultaneous XY-PLS

`main_xy_pls.py` fits the unregularized simultaneous predictor/response PLS
algorithm in `task_latent/model/xy_pls.py`. It has independent predictor and
response component counts (`n_predictor_components` and `n_response_components`) and uses no nuclear, L2, smoothness, or
sparsity penalty:

```sh
python main_xy_pls.py -s 01 -d language --n-predictor-components 10 --n-response-components 10 --save-model --save-responses
```

The component reduction is calculated in the same HRF basis used by `main.py`.
Full-fit outputs are written below `outputs/xy_pls/{dataset}/sub-{subject}/`.
Because the model is centered, it also stores an original-space intercept.
`response_weights.nii.gz` contains the response weight matrix `G.T` and should
not be interpreted as the nuclear-model `Vt_` output.

Choose component counts with whole-run cross-validation:

```sh
python tune_xy_pls.py -s 01 -d language \
	--n-predictor-components 5 10 15 --n-response-components 5 10 15 --n-splits 5 --seed 0 \
	--out outputs/language/sub-01/xy_pls_sweep.pkl
```

Training design scales are computed separately within each fold and applied to
both held-out and training runs. R² pools residuals across held-out runs and
uses a within-run mean for each run's SST. Folds missing a modeled condition or
training scale are reported and excluded. Cross-validation ranks the Cartesian
`q`/`u` grid by pooled finite held-out voxel R², with fewer
predictor/response component grid by pooled finite held-out voxel R², with fewer
