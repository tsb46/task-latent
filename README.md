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

For example, tune hyperparameters with:

```sh
python -m cli.tune_lambda -s 001 -d euskalibur --out outputs/tuning.pkl
```

The tuning report is standalone; the fitting command does not read it
automatically. Pass chosen hyperparameters to the fitting command explicitly.

