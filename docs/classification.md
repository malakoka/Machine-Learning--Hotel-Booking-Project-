# Booking cancellation classification

The target is `IsCanceled`. Compare Gaussian Naive Bayes, Logistic Regression, and Random Forest on the same grouped folds. Use the original booking input fields from `src/features/booking_features.py`. Dates, counts, and categories pass through the shared train-fitted preprocessing pipeline.

## Regenerate the experiment and predictor

Run from the repository root after `python main.py analyze`.

```powershell
python main.py classification baseline
python main.py classification cv
python main.py classification tune-gnb
python main.py classification tune-logistic
python main.py classification tune-rf
python main.py classification cv-tuned
python main.py classification threshold-stability
python main.py classification freeze
python main.py classification final-test
python main.py classification register
python main.py classification predict --input docs/adr_example.csv
```

The freeze uses mean grouped cross-validation F1 and validation F1 as the tie-breaker. The original selection protocol checks for the tuned Random Forest and the documented threshold stability criteria. The final evaluation fits the frozen configurations on train and validation, scores the reserved test set, and saves the selected pipeline. Registration verifies the trained pipeline and frozen configuration and records their fingerprints.

`classification compare` and `compare-cv` display development metrics. `feature-importance`, `probability-analysis`, and `error-analysis` produce further diagnostics in `outputs/classification/`. Read the new run’s scores in `outputs/classification/final_test_results.json` and its settings in `outputs/classification/final_configuration.json`.

The CLI accepts a CSV with the original booking input columns. From Python, load `ClassificationPredictor` from `src.inference.predict_cancellation` and supply one booking dictionary. Predictions return the class, label, estimated cancellation probability, and decision threshold.
