# City Hotel Booking ML

This project uses the City Hotel (H2) dataset to predict average daily rate (ADR), predict booking cancellations, and discover booking segments. It compares baseline and tuned models and includes a separate PCA/LDA study. Run the workflows from `main.py`.

## Results for TA review

See the [results summary](results/README.md) for the model comparisons, final metrics, and plots. The published results are a snapshot of the evaluation run. The program writes fresh runs to its local outputs directory.

## Set up and prepare the data

From the repository root in PowerShell, using Python 3.14:

```powershell
py -3.14 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force -Path data/raw | Out-Null
```

Place the original H2 dataset at `data/raw/H2.csv`. If you need a copy, use the [H2 CSV mirror](https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv). The expected SHA-256 is `6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4`.

```powershell
& $python main.py analyze
& $python main.py --help
```

Preparation reuses `artifacts/split/assignments.csv` and `metadata.json`. It creates the prepared train and validation data, the holdout, exploratory reports in `outputs/eda/`, and fitted preprocessing objects in `artifacts/preprocessing/`.

## Run the experiments

Use the project Python executable in these commands. The task guides show `python` on the assumption that the project environment is active.

| Task | Commands and outputs |
|---|---|
| ADR prediction | `main.py regression train`, then `regression evaluate`. See [the regression guide](docs/regression.md) for the KNN supplement, CatBoost benchmark, and report locations. |
| Cancellation prediction | Run the [classification sequence](docs/classification.md) to train, tune, freeze, evaluate, and register the predictor. |
| PCA and LDA | `main.py classification pca-lda`. See [the PCA/LDA guide](docs/pca_lda.md). |
| Clustering | Follow the [clustering sequence](docs/clustering_walkthrough.md) from the baseline and audit through comparison, stability, and final segmentation. |

Use `python main.py <task> --help` to see the available commands and options.

## Predict from a booking CSV

```powershell
& $python main.py regression predict --input docs/adr_example.csv
& $python main.py classification predict --input docs/adr_example.csv
$finalRun = (Get-ChildItem artifacts/clustering/final -Directory -Filter 'run-*' | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
& $python main.py cluster predict --run $finalRun --input docs/adr_example.csv --output tmp/segments.csv
```

Run the training and artifact setup for each task first. The clustering example uses the newest `cluster fit` run.

## How the repository is organized

- `src/data/` reads and validates H2. `src/features/` defines the booking inputs and leakage exclusions. `src/preprocessing/` prepares the shared data and provides reusable transformations.
- `src/regression/`, `src/classification/`, and `src/clustering/` contain the experiments. `src/evaluation/` holds the ADR audit and evaluation. `src/inference/` loads models for ADR and cancellation predictions.
- `data/` and `artifacts/` contain local inputs and generated objects. The shared split manifest is tracked for reproducibility. The raw and prepared datasets, fitted models, and reports generated in `outputs/` stay local.
- Run tests with `& $python -m unittest discover -s tests -v`. Prepare the data and run `classification register` before running the saved-classifier tests.

Identical admitted input groups stay in the same partition. Supervised feature transformations are fit inside each training fold, and the test set is scored after model selection. The grouped random split estimates same-era performance. H2 does not verify the exact booking-time availability of every admitted field.

[GitHub repository](https://github.com/malakoka/Machine-Learning--Hotel-Booking-Project-)
