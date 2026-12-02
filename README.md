# Task-latent response regression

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
