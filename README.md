# Task-latent response regression

The project provides a nuclear-norm model and an opt-in response-curve fused
model. The fused model estimates one response curve for each task-condition
pair and voxel, sharing coefficients across runs and encouraging curves to be
similar. Every pair remaining after loader filtering is modeled the same way;
instruction-labeled pairs receive no special treatment.

## Fit the fused model

```sh
python main.py -s 02 -d multitask --model fused --lambda_fusion 1.0 \
  --n_jobs 1 --save_responses
```

`--lambda_fusion` is required for the fused model; `1.0` is an example, not a
recommended default. The active SCS solver options include `--max_iter`,
`--tol`, `--voxel_batch_size`, `--n_jobs`, `--save_model`, and `--response_dt`. `--n_jobs`
is the number of workers used to fit voxel batches; its default of `1` preserves
the existing serial behavior. Fused outputs go under
`<out_dir>/<dataset>/sub-<subject>/`. Existing output files may be overwritten.

For voxel $v$, condition-pair $c$, and run $r$, the model minimizes

$$
\frac12\sum_r\left\|y_{rv}-\sum_c X_{rc}\beta_{cv}\right\|_2^2
+\lambda_{\rm fusion}\sum_{i<j}
\left\|\Phi(\cdot)(\beta_{iv}-\beta_{jv})\right\|_{L^2}.
$$

The first term fits observed run time series. The second penalizes differences
between whole fitted response curves, using trapezoidal integration over the
response-time grid. The initial graph connects every pair with equal weight.
Each voxel is fitted independently; the fused model has no spatial or
low-rank penalty. Its data-fitting loss is a sum, not an average, so the
effective meaning of lambda depends on run count, signal scaling, sampling,
event design, and graph size. Explore a grid that includes zero and multiple
orders of magnitude rather than transferring a value blindly.

Task designs use one pooled Frobenius normalization per condition and the same
condition-major $K$ columns in every run, with zero blocks for absent pairs.
Saved coefficients and curves correspond to these normalized designs; divide a
condition's coefficients or kernel by its saved `condition_scales` value to
recover its raw-design kernel. The CLI's
loader z-scores fMRI within each run, so coefficients are relative to that
signal scale. A zero-duration event occupies one `basis.dt` sample in the
existing design; inspect grouped-event durations. Saved responses are sampled
$\Phi\beta$ curves, not boxcar predictions or claims about a continuous
unit-area impulse. Check convergence, design support, and residuals before
interpreting fitted similarities. Unmodeled artifacts can bias fitted task
effects; nuisance/confound support is deferred to future work.

## Adaptive fusion

Add `--adaptive_fusion` to either the fit or tuning command to replace equal
edge weights with per-voxel, per-condition-pair weights. The global
`--lambda_fusion` still controls overall strength. `--adaptive_ridge_alpha`
sets the nonnegative ridge strength for the preliminary fit (default `1.0`;
zero selects minimum-norm least squares). Ridge is applied to coefficients in
the curve-metric coordinates used by fusion, not to the final objective.

For each voxel, the pilot estimates kernels from the training runs. Edge
distances are integrated L2 distances between these curves. Divide each
distance by the median positive edge distance, compute `1 / (0.1 + distance)`,
normalize those values by their median, then clip to `[0.1, 10]`. If all pilot
distances are zero, all weights are one. Weights are calculated in voxel
batches and are not saved as a full edge-by-voxel matrix. Distances remain
amplitude-sensitive and, with the current CLI designs, use the
condition-normalized kernel scale. Adaptive weights do not implement shape-only
fusion.

Adaptive tuning computes condition normalization from each training fold and
uses the same scales for its validation runs; the ridge pilot also uses only
training responses. A lambda selected on training subsets can need retuning
for a full-data refit because design normalization and loss size change.
Held-out runs are still independently z-scored by the loader. Compare against
unweighted and no-fusion baselines, inspect convergence, and use nested or
independent validation when assessing a tuned procedure.

## Estimator API

The estimator accepts aligned lists of run designs and response arrays. Each
`X_runs[r]` has shape frames × (conditions × basis functions), and each
`Y_runs[r]` has shape frames × voxels. Columns must use the same condition
order in every run.

```python
from task_latent.model.fused_regression import FusedResponseRegressorSCS

model = FusedResponseRegressorSCS(
    lambda_fusion=1.0,
    basis=basis,  # response-time samples × basis functions
    times=response_times,
)
model.fit(X_runs, Y_runs)
task_prediction = X_runs[0] @ model.coef_
```

The fitted coefficient matrix `model.coef_` is ordered by condition, then basis
function. Prediction for a run is the task design multiplied by that matrix.
Use the same basis and response-time grid as the fit when reconstructing
response curves.

`FusedResponseRegressorSCS` in the same module is the SCS-based estimator used
by the main CLI and diagnostics. It has `fit`, `predict`, `score`, and
`score_detailed` methods and no `rho` argument. Its `converged_` reflects SCS
stopping criteria rather than the custom ADMM solver's additional stationarity
checks. SCS uses normal-equation data, so weakly identified designs require
care. Increasing `n_jobs` creates additional solver workspaces and consumes
more memory.

## Compare SCS and the fused ADMM solver

Run the small synthetic comparison or use a seeded sample of actual voxels:

```sh
uv run python benchmark_fused_scs.py
uv run python benchmark_fused_scs.py --subject 02 --dataset multitask \
  --voxels 4 --lambda-fusion 1 --rho 3 --tol 0.0001 --max-iter 1000
```

Both implementations minimize the same objective above. SCS represents each
curve-distance penalty with a second-order cone and reuses a workspace across
independent, cold-started voxel solves. Reported objectives are evaluated
independently in physical coefficients, including the full residual loss.
The report includes solver wall times (including setup), convergence status,
iterations, objective agreement and prediction differences. The process exits
with a nonzero status if either solver fails to converge or objectives differ
by more than `--objective-atol` plus `--objective-rtol` times the SCS objective.

The same nominal tolerance does not mean equivalent stopping tests; the custom
solver additionally checks stationarity in weak design directions. Compare
solutions and convergence before interpreting timings. SCS runs serially; the
custom solver uses `--batch-size` and `--n-jobs`, with `--blas-threads` setting
the BLAS thread limit. Voxel selection uses `--seed`; it is not an anatomical
ROI. Real-data mode loads the complete dataset before selecting voxels, and the
complete graph can make SCS setup or solves expensive even for a few voxels.
Use `--help` for all options.

## Optional diagnostics

The standalone diagnostic command performs seeded whole-run cross-validation
over a user-supplied lambda grid:

```sh
python scratch/diagnose_fused.py --subject 02 --dataset multitask \
  --lambdas 0 0.01 0.1 1 10 --n_splits 5 --seed 0 \
  --max_voxels 100 --max_iter 1000 --tol 0.0001 \
  --voxel_batch_size 128 --n_jobs 1 --out fused_diagnostics.pkl
```

The diagnostic `--n_jobs` option uses the same worker-count semantics and
default. Increasing workers can increase peak memory because multiple voxel
batches are processed concurrently. Start with a small worker count and batch
size, monitor memory, and avoid nested BLAS parallelism when using multiple
workers. For example, cap common BLAS/OpenMP pools to one thread per worker
with `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and `MKL_NUM_THREADS=1`
when launching either command; adjust these limits for the machine and BLAS
implementation in use.

The lambda values are illustrative. `--max_voxels` selects the first N mask
voxels consistently across runs; it is not an anatomical or representative
ROI. The output parent must exist and the pickle must not already exist. Only
load pickle files from trusted sources. Task and family composition holdouts
are derived from task identities in grouped events and remove complete runs,
including mixed-task runs. Family assignments are exploratory, based on task
names, and can be reviewed in the report. These analyses assess sensitivity to
run composition; they do not estimate prediction for an unseen task.

The diagnostics report design rank and conditioning, event support, folds,
lambda-sweep scores, convergence, curve distances, and composition stability.
Folds without training coverage for a modeled pair are skipped. Compare scores
on the same folds and voxels, and inspect convergence and residuals. After
selecting lambda, use an independent test set or nested validation for a less
biased final estimate when feasible.

**Preprocessing caveat:** the loader z-scores each complete run before the
cross-validation split, including runs later held out. Thus CV uses whole-run
z-scoring and is transductive with respect to that preprocessing step; it is
not a fully prospective evaluation. The diagnostic scores do not use held-out
responses to fit model coefficients; they are based on task-only predictions.

## Lambda fusion tuning

Use the dedicated tuning runner to compare fusion penalties with whole-run
cross-validation and rank them by mean finite held-out voxel R-squared:

```sh
python tune_lambda_fusion.py --subject 02 --dataset multitask \
  --lambdas 0 0.01 0.1 1 10 --n_splits 5 --seed 0 \
  --max_voxels 100 --voxel_batch_size 128 --n_jobs 1 --verbose \
```

With `--verbose` (or `-v`), the runner prints lambda, fold, validation-run,
convergence, edge-fusion, and R-squared progress. Output is silent apart from
the final summary by default. The report contains `ranked_lambdas`,
`best_lambda_fusion`, and the complete
`lambda_sweep` result. It uses the same whole-run preprocessing caveats and
fold rejection rules as `diagnose_fused.py`; tune, then use independent data
for a less biased final estimate.

## Fused-model fusion summary

Summarize pairwise response-curve fusion from a saved fitted model:

```sh
python fusion_summary.py \
  --model outputs/sub-02/fused/multitask/model.pkl \
  --dataset multitask --subject 02 \
  --fusion-tolerance 0.01 --voxel-batch-size 128 \
  --out fusion_summary.pkl --csv fusion_edges.csv --json fusion_summary.json
```

The script uses `fusion_summary` to report integrated pairwise curve distances,
fused edge counts and fractions, and mean edge distances. Supplying
`--dataset` and `--subject` reloads normalized runs to derive informative
voxels. Alternatively, pass `--informative-mask mask.npy` or use
`--voxel-indices roi.npy` for a selected voxel region.

## Further reading

- [Fused regression tutorial](scratch/FUSED_LASSO_TUTORIAL.md): response-curve
  geometry, optimization, and interpretation.
- [Fused estimator](task_latent/model/fused_regression.py)
- [Fused diagnostics](task_latent/model/fused_diagnostics.py)
- [Diagnostic command](scratch/diagnose_fused.py)
