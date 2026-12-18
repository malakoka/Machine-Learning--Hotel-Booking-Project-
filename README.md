# City Hotel Booking ML

Use the City Hotel (H2) dataset to predict average daily rate (ADR) and cancellations, and to find booking segments. All workflows run through `main.py`.

[View the results, model comparisons, and plots](results/README.md)

## Setup

Run from the repo root in PowerShell with Python 3.14.

```powershell
py -3.14 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force -Path data/raw | Out-Null
```

Save the original H2 CSV as `data/raw/H2.csv`. Its SHA-256 is `6796f5b9b2b9e7281662b29730fc2880f8e614107d0d14d09be2ede1a6e605a4`. [Download H2.csv](https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv)

```powershell
& $python main.py analyze
& $python main.py --help
```

`analyze` reuses the shared split in `artifacts/split/`. The dataset, trained models, and virtual environment stay local.

## Demo

Once the models are trained and the classifier is registered, run the example booking through all three predictors.

```powershell
$booking = 'docs/adr_example.csv'
& $python main.py regression compare
& $python main.py regression predict --input $booking
& $python main.py classification predict --input $booking

$run = (Get-ChildItem artifacts/clustering/final -Directory -Filter 'run-*' |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
& $python main.py cluster predict --run $run --input $booking --output tmp/ta-demo-segments.csv
Get-Content tmp/ta-demo-segments.csv
```

## Application

A local web application wraps every result (predictions, model comparison, tuning, clustering, PCA/LDA, leakage audit).
Build the interface once, then start it from `main.py`:

```powershell
& $python -m pip install -r requirements-app.txt
cd app\frontend; npm install; npm run build; cd ..\..
& $python main.py app
& $python main.py app --check
```

`--check` tests every feature before a demo. Setup details and how to extend it are in [docs/app.md](docs/app.md).

## Reproduce the experiments

The task guides list the training and evaluation commands. Use the project environment for each run.

- [ADR regression](docs/regression.md)
- [Cancellation classification](docs/classification.md)
- [PCA and LDA](docs/pca_lda.md)
- [Clustering](docs/clustering_walkthrough.md)

After preparing the data and registering the fitted classifier, run the tests with `& $python -m unittest discover -s tests -v`.

[GitHub repository](https://github.com/malakoka/Machine-Learning--Hotel-Booking-Project-)
