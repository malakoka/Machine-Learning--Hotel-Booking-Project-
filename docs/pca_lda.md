# PCA and LDA: baseline representation comparison (Section 9)

These are **baseline representation comparisons**. Each classifier keeps one
fixed, untuned setting across its three runs, so the differences come from the
feature representation alone. They are not the tuned classification results.
Connect them to the team's separate tuning work before choosing a final model.

## How to run

```powershell
.\.venv\Scripts\python.exe main.py analyze          # only if data/processed/ is missing
.\.venv\Scripts\python.exe main.py classification pca-lda
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_pca_lda.py" -v
```

`pca_lda.py` creates its output folders. It writes tables and figures to
`outputs/pca_lda/` and the six fitted pipelines to `artifacts/pca_lda/`. That
folder is Git-ignored, so the pipelines stay out of the ZIP. Regenerate them
with the command above before the discussion. A run takes about 1.5 minutes.

## Data and leakage controls

- The script reads only `data/processed/train.csv` (55,930 rows) and
  `data/processed/validation.csv` (11,887 rows). It never reads the reserved
  test file. `tests/test_pca_lda.py` fails if the experiment code names that file,
  either as a literal string or as a path built from pieces at run time.
- `group_id` comes from `artifacts/split/assignments.csv`. It is joined by
  `source_row_id` with a left merge, which keeps the row order. The script stops
  if it finds a duplicate row ID, a missing group ID, a row labelled with
  another partition, or a group that appears in both train and validation.
- Cross-validation uses `StratifiedGroupKFold(n_splits=5, shuffle=True,
  random_state=42)` on the training rows only. It is built once as a list and
  the same list is used for all six configurations. The script checks that every
  training row is scored exactly once and that no group falls on both sides of
  any fold. `outputs/pca_lda/cv_folds.csv` stores `source_row_id`, `group_id`
  and the fold number.
- Each fold fit starts from the original `RAW_INPUTS` columns and uses a new
  pipeline:
  `make_preprocessor("classification", scaled=True)` → `to_dense` → reducer
  (`passthrough`, PCA or LDA) → a fresh classifier. The script checks that the
  fitted scaler, and PCA where used, saw only the fold's training rows. After CV,
  each configuration is refitted on the full training partition and scored
  once on validation.
- Further checks: transformed values are finite, predictions are identical with
  and without the target and outcome columns present, and every saved pipeline
  gives identical predictions after being reloaded in a new Python process.
- `random_state=42` is set for LogisticRegression, PCA and the folds.
  GaussianNB and LDA have no random state.

## What goes into PCA and LDA

The existing classification preprocessor turns the 19 raw inputs into **124
encoded columns**:

| Block | Columns | Treatment |
|---|---|---|
| Plain numeric (4) | ArrivalDateYear, Adults, Children, Babies | median impute, standardize |
| Log numeric (5) | LeadTime, StaysInWeekendNights, StaysInWeekNights, PreviousCancellations, PreviousBookingsNotCanceled | median impute, log1p, standardize |
| Binary (3) | IsRepeatedGuest, HasCompany, ChildrenMissing | most-frequent impute, kept as 0/1 (not scaled) |
| Cyclic (4) | month and weekday sin/cos | passed through unchanged (already in [-1, 1]) |
| Categorical (6 → 108) | Meal, MarketSegment, DistributionChannel, ReservedRoomType, Agent, CustomerType | "Unknown" impute, one-hot with rare levels (fewer than 25) grouped |

The output is a sparse matrix. `to_dense` turns it into a normal array, because
full-SVD PCA, LDA and GaussianNB need dense input. `to_dense` lives in
`src/classification/pca_lda.py`, so saved pipelines can be loaded again in a fresh process.

## PCA: explained variance and the number of components

`PCA(n_components=0.95, svd_solver="full", random_state=42)` keeps the fewest
components whose cumulative explained variance reaches 95%. This is a
variance-retention rule: we keep 95% of the spread in the encoded training data
and drop the 5% spread over the remaining directions. It is the rule documented
in the scikit-learn PCA reference and the same threshold the repository's
exploratory PCA uses. The full spectrum is in
`outputs/pca_lda/pca_explained_variance.csv` and `pca_variance.png`.

The retained dimensions are reported in the comparison table. Each CV fold selects its own component count using only that fold’s training rows. Standardized numerical features and one-hot indicators can have different variances, so consider which booking attributes the components emphasize.

## LDA

`LinearDiscriminantAnalysis(solver="svd", n_components=1)` is used as a
transformer inside the pipeline. LDA can produce at most
min(number of classes − 1, number of features) directions. Its directions are
built from the differences between class means, and with 2 class means there is
only one difference, so a binary cancellation target allows **one discriminant
direction**. Unlike PCA, LDA uses the training labels to find that direction. It
is still fitted only on each fold's training rows (and on the training partition
for the final fit), never on scored rows.

`outputs/pca_lda/lda_projection.png` shows the one LDA value for training
(left) and validation (right) bookings. Both use the same training-fitted
transformation and the same histogram bins, and each class is normalized to
density 1. Use the plot to inspect separation and overlap across the two partitions.

## Results

Read the regenerated comparison table and figures in `outputs/pca_lda/`.

## Limitations

- These are untuned baselines. Tuning (for example a smaller PCA variance target,
  a component count chosen by CV as in the scikit-learn pipelining example, or
  Logistic Regression's C) may change the ranking.
- PCA runs on a mix of standardized numeric, unscaled binary/cyclic and one-hot
  columns. The 95% rule is a variance rule and does not consider the target. A
  different scaling of the one-hot block would give different components.
- Validation is one development split. The reserved test set was not used, and
  must be kept for the final selection.
- The grouped random split estimates same-era performance. It is not a
  future-period evaluation (see the main README).

## Official scikit-learn examples adapted

- [Pipelining: chaining a PCA and a logistic regression](https://scikit-learn.org/stable/auto_examples/compose/plot_digits_pipe.html):
  PCA inside a Pipeline before the classifier, and the explained-variance spectrum plot.
- [Comparison of LDA and PCA 2D projection of Iris dataset](https://scikit-learn.org/stable/auto_examples/decomposition/plot_pca_vs_lda.html):
  `LinearDiscriminantAnalysis(...).fit(X, y).transform(X)` plotted by class
  (one dimension here because the target has two classes).
- [Importance of Feature Scaling](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_scaling_importance.html):
  the same classifier in pipelines with and without an extra step, compared on
  held-out data. It also shows why features are scaled before PCA.
- References: [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
  (`n_components` between 0 and 1 with `svd_solver="full"`) and
  [LDA user guide, section 1.2.1](https://scikit-learn.org/stable/modules/lda_qda.html)
  (output dimension is less than the number of classes).
