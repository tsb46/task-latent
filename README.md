# Task-latent response regression

## Independent-subspace workflow

The intended workflow uses an independently estimated spatial subspace to fit
task responses, with restricted, regularized, and ordinary least-squares (OLS)
model variants. The regularized model allows coefficients outside the
subspace, controlled by a penalty; the restricted model confines them to the
subspace. OLS is an unregularized comparison.

Each workflow processes one subject and loads dedicated `task-rest` runs
separately from task runs. For final model selection, a flat whole-run
cross-validation pass evaluates all candidates on the same folds: each fold
fits on training runs and scores complete held-out runs. Training partitions
must cover every modeled condition; unsupported folds stop the analysis.

For example, tune subspace dimensions and penalty strengths for subject 01:

```sh
python tune_lambda.py -s 01 -d language --k 5 10 \
  --lambdas 0 0.1 1 10 --out report.pkl
```

Add `--verbose` (or `-v`) to print rest PCA and CV preparation progress,
followed by each candidate and fold's held-out mean voxel R², mean MSE,
valid-voxel count, training coefficient energies, and fit/score times. Pooled
held-out metrics are also printed for every candidate. Timings are for the
individual fit and scoring calls, not shared fold preparation.

Then fit using the selection in the tuning report:

```sh
python main.py -s 01 -d language --tuning-report report.pkl --out_dir outputs
```

Alternatively, fit explicit choices without a tuning report, for example:

```sh
python main.py -s 01 -d language --model regularized --k 5 --alpha 0.1 --out_dir outputs
```

The `--model` choices are `restricted`, `regularized`, and `ols`;
`--k` and `--alpha` control subspace size and regularization where applicable.
The fitting output directory must be empty; the model pickle is always saved.
The report, brain maps and diagnostics can be large. Tuning report window
metrics are compact; pooled overall metrics retain voxelwise arrays. Tuning
also saves plots of scores versus penalty and K and coefficient energy versus K.
Load tuning reports only if trusted: pickle files can execute arbitrary code.
The updated fit workflow saves the rest basis and leading complement component
maps, coefficient-energy CSV, diagnostic pickle, spectrum, loading plots, and
per-condition response-curve NIfTIs. A zero-rank map set is omitted. The full,
within-subspace, and outside-subspace coefficients remain in `model.pkl`, with
energy summaries in `coefficient_energy.csv`; their separate `coef_full`,
`coef_in`, and `coef_out` NIfTI maps are no longer saved. OLS is evaluated once
per fold; its reported decomposition uses the largest requested $K$, without
changing the OLS predictions.

### Response-curve NIfTIs

The updated workflow saves three 4D NIfTIs for each task-condition pair by
default: the full response and its within- and outside-subspace components.
The fourth dimension indexes time. Filenames use task and condition labels,
for example `task-stroop_condition-StroopCon_full.nii.gz`, with `_in` and
`_out` counterparts under `responses/`. Unsafe characters are UTF-8
percent-encoded; long or colliding names receive a stable hash suffix. The
`responses/index.csv`
columns `file`, `file_in`, and `file_out` identify the corresponding files;
`task` and `condition` supply their labels, and `dt_seconds` gives the time
step. `--response-dt` sets this step in seconds (default: 1); the legacy
`--save-responses` flag is retained as a no-op.

These are modeled HRF impulse responses, computed as the sampled spline basis
$H$ multiplied by the raw-design coefficients, not measured signals or
condition-specific held-out prediction time series. Their amplitudes follow
the fitted regressor preprocessing and are not necessarily percent signal
change. Samples are at $t = 0, dt, \ldots, \lfloor duration/dt \rfloor dt$;
the basis is not extrapolated beyond its duration. Response-energy diagnostics
use the original HRF basis grid (normally 0.1 seconds), which can differ from
the exported grid; coarse sampling can therefore change numerical integrals.

### Response-curve energy diagnostics

The fit and tuning workflows report response-curve energies in addition to
the existing coefficient-energy diagnostics. For each task-condition pair,
the within- and outside-subspace response curves are reconstructed from the
**raw-design** coefficients and the sampled HRF basis. Their squared values
are integrated over `HRFBasis.times` using the trapezoidal rule and summed
over voxels. For the model's orthogonal spatial components, their energies
sum to the full response energy. These are not sums of squared coefficients.
The supplied HRF grid and units define a common modeled response, not the
actual condition-specific event duration or held-out prediction time series.

For each condition, the within-subspace fraction is its within-subspace energy
divided by its full energy; the outside fraction is defined analogously. The
overall fraction is the ratio of summed component energy to summed full energy,
so it weights conditions by their full energy. The mean and median of the
per-condition fractions instead give each included condition equal weight.
Conditions with exactly zero full energy have undefined fractions and are
excluded from these per-condition summaries. In both CLIs,
`--min-response-energy` sets an absolute threshold: a condition is included
only when its energy is greater than the threshold. The energy-weighted overall
fraction includes all conditions regardless of the threshold. If the total
full energy is zero, the overall fraction is undefined.

The fit writes `response_energy.csv` and stores the complete summary under
`response_energy` in the diagnostics pickle. The tuning report stores each
training fold's summary and saves a response-energy CSV for every candidate,
fold, and condition. Its response-energy-versus-K plot shows the mean of
finite fold medians, with the best regularized alpha selected separately at
each K by CV R². Use the same threshold in both CLIs for comparable summaries.

These quantities describe fitted response curves, not independent predictions,
predictive R², or a decomposition of held-out performance. The fit workflow
describes the full-data fitted model; tuning describes each candidate's
training-fold fit, not the held-out runs used for scoring. Weak fitted curves
can be dominated by noise, and their fractions can be unstable; an energy
threshold changes which conditions contribute and is not a significance test.
The diagnostics do not change candidate scoring or model selection.

### Task-aligned rest-subspace rotation

Each fit also computes an orthogonal rotation of the selected rest basis,
ordered by the energy of the reconstructed **inside-subspace** HRF responses.
It uses the original HRF grid and trapezoidal integration, without centering
conditions or normalizing their individual energies. Each task receives equal
total weight, divided equally among its conditions. Consequently, stronger
responses still have more influence within a task. These are modeled response
curves, not the actual event-duration-weighted time series.

- `task_aligned_basis.nii.gz` contains the rotated voxel maps in direction
  order, and is omitted when K is zero.
- `task_aligned_spectrum.csv` gives each direction's task-weighted energy and
  fraction of the total. Fractions are undefined (NaN) when energy is zero.
- `task_aligned_condition_energy.csv` gives each condition's weight and its
  **unweighted** energy and within-condition energy fraction per direction.
- `diagnostics.pkl`, under `task_aligned_rotation`, additionally stores the
  rotation matrix (relative to `model.Q`), maps, condition order, weights,
  HRF times, and signed condition curves with shape
  `(conditions, times, directions)`.

The rotation is an in-sample descriptive summary; it does not change model
coefficients, predictions, tuning, or scoring. Signs are fixed by making the
largest-magnitude voxel of each map positive, but have no intrinsic meaning.
Individual directions are unstable for equal or nearly equal eigenvalues;
zero-energy directions are arbitrary. Fractions are not held-out R² or
evidence that a particular number of neural dimensions exists. Conditions,
their weights, HRF grid, and raw-design units affect the result. In particular,
`--min-response-energy` does not filter or reweight the rotation. Validate
directions and dimensionality on independent whole runs.

## Summarize a saved model

Run the summary against a trusted existing model pickle:

```sh
python regression_summary.py --model path/to/model.pkl \
  --out summary.pkl --json summary.json
```

The pickle's defining model module must be importable; **never load untrusted
pickles**, which can execute arbitrary code. `--subject` and `--dataset` are
optional metadata checks, or can fill missing metadata. The summary does not
reload data or refit the model. It prints the diagnostics and stores the full
dictionary (including energies, spectrum, maps, and loadings supplied by the
diagnostic function) in the pickle report. JSON is optional and replaces arrays
or sequences over 4096 elements with size/shape descriptors; non-finite numbers
become `null`. Output files must be new and their parent directories must
already exist. The old summary's data-reloading, voxel-R², CSV, batch-size, and
verbose options are no longer part of this CLI.

## Interpretation and validation

- **Independent rest:** estimate the subject's subspace from separate resting
  runs, not task responses or held-out task runs. Confirm matching subject,
  voxel mask, ordering, and preprocessing between rest and task data. Rest
  subspaces can contain motion or physiological artifacts and are not
  automatically task-specific or noise-free.
- **Nuisance treatment:** independent rest does not replace motion, drift, or
  physiological confound handling. Check what preprocessing and nuisance
  regression were actually applied; the existing preprocessing does not
  automatically regress fMRIPrep confound tables. Avoid learning nuisance
  transformations from validation responses and treat train/validation data
  consistently.
- **Whole-run cross-validation:** keep each physical run entirely within one
  partition. Estimate all data-dependent design scales and any task-derived
  transformations from training runs only and apply them to validation runs.
  Check training coverage of all conditions and report invalid folds rather than
  silently scoring unsupported conditions.
- **Selection and performance:** the flat selection pass uses the same held-out
  folds to compare model families and choose `k` and penalty. Each candidate's
  predictions are held out from its fold's fit, but the winning score is
  selected because it performed well on those same folds and is therefore
  generally optimistic as an estimate of the selected model's performance.
  The full-data refit's in-sample fit is not an independent performance estimate
  either. For a less biased assessment, evaluate the complete selection and
  refitting procedure on independent task runs not used for selection; report
  the selection procedure, folds, and uncertainty alongside the scores.
- **Penalty scale:** lambda/alpha values apply to the scaled design used during
  fitting, not necessarily the raw design. Fit scales on each training fold,
  reuse them on its validation fold, and compute new full-data scales for the
  final refit. Grid values are illustrative and cannot be transferred blindly
  across scaling conventions or datasets. The objective uses a sum of squared
  errors, so a fixed alpha has a weaker relative effect when the number of
  training frames increases. Cross-validation and refit training sizes are
  recorded in the report.
- **Window scoring:** task and condition metrics use rows whose design exceeds
  $10^{-10}$ of the run's condition-block maximum, scoring the full prediction.
  Windows can overlap and include HRF tails; these are not isolated effects.
- **PCA and numerical rank:** rest runs are pooled in memory as float64 and
  analyzed with scikit-learn PCA. Small inputs use full SVD; large inputs use
  a seeded randomized approximation. PCA may require additional workspace;
  the voxel batch size limits variance calculation and regression blocks, not
  PCA memory. Spectral degeneracy may rotate components. The complement
  spectrum uses a Gram matrix and may not resolve very weak directions.
- **Provenance:** report reuse checks subject, mask, design labels, run IDs and
  scales, but does not fingerprint all BOLD values or event timings; regenerate
  the report after changing data or preprocessing.
- **Coefficient diagnostics:** energies and spectra are properties of the raw
  coefficient matrices as defined by the diagnostics, not predictive R² or
  explained variance. Their magnitude depends on design and coefficient
  scaling; compare only compatible models. The summary does not compute fit
  metrics or substitute for held-out CV.
