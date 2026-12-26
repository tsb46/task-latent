# Task-latent response regression

## Command-line workflows

Run the commands below from the repository root using a Python environment with
the project dependencies installed. Installing the `task_latent` package itself
is not required. Data, template, and relative output paths are resolved from the
current working directory. Add `--help` to any command for all options.

| Command | Purpose |
| --- | --- |
| `python -m cli.main` | Fit the task regression model and save scores, maps, and optionally the model. |
| `python -m cli.fit_pca` | Fit spatial PCA to a subject's resting-state runs. |
| `python -m cli.tune_lambda` | Cross-validate a hyperparameter grid and save a report. |
| `python -m cli.compare_subspaces` | Compare saved task-regression and rest-PCA subspaces. |
| `python -m cli.evoked_bias` | Test whether task/rest similarity reflects ongoing activity rather than evoked responses. |

For example, tune hyperparameters with:

```sh
python -m cli.tune_lambda -s 001 -d euskalibur --out outputs/tuning.pkl
```

The tuning report is standalone; the fitting command does not read it
automatically. Pass chosen hyperparameters to the fitting command explicitly.

### Is task/rest similarity caused by ongoing activity?

Task betas contain residual ongoing activity, which resembles rest. A task
subspace can therefore match rest PCs even if the task evoked nothing.

```sh
python -m cli.evoked_bias -s 001 -d euskalibur \
    --fit-dir outputs/euskalibur/sub-001 \
    -o outputs/euskalibur/sub-001/evoked_bias
```

`--fit-dir` is a `cli.main` output directory; its penalties are reused. The
command compares three quantities along rest PCs estimated from half of the rest
runs:

- **Naive:** energy of the run-averaged task betas (evoked plus ongoing).
- **Pseudo-task:** the same, with task designs fit to the other half of the rest
  runs, where nothing was evoked.
- **Cross-run:** products of betas from different runs only. Ongoing activity
  averages to zero, so values can be negative.

| Result | Reading |
| --- | --- |
| Naive ≈ pseudo-task, cross-run ≈ 0 | Similarity is explained by ongoing activity |
| Naive > pseudo-task, cross-run > 0, high share | Evoked responses occupy the rest subspace |
| Cross-run > 0, low share | Evoked responses are mostly outside the rest subspace |

`bias_fraction` is the part of the naive energy that is not reproducible across
runs. Energies are in fitted-signal units (fraction of BOLD variance); raw-beta
energies are in `results.csv` with `units=beta`. If the pseudo-task's principal
angles are as good as the real ones, angles cannot answer the question.

Two further results concern what conditions have in common:

- `--common-response` repeats the test (cross-run, pseudo-task and all
  statistics) with one response per task instead of one per condition. Each
  condition's regressors are summed, unscaled, into a single 14-function HRF
  basis, as if every trial had the same label. This averages over more trials, so
  estimates contain less ongoing activity, but it only describes the shared
  response. Rows have `model=common` in `results.csv`.
- The **sharing ratio** (always computed, `model=sharing`) tests whether a shared
  response exists: cross-run products of *different* conditions divided by those
  of the *same* condition. 1 means one response for all conditions; 0 means
  unrelated responses. It is reported inside and outside the rest subspace.

Tasks are never merged into one response.

Every single-run design must be full rank, which excludes the multitask dataset,
and each task needs at least five runs. Cross-run energy is time-locked to the
task but not necessarily neural. Add `--simulate` to validate the estimators on
simulated BOLD with the real designs.
