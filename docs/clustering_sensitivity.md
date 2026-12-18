# Step 4 feature sensitivity

Run the six-method comparison first. Pass the `report.json` from that run to the
sensitivity command at the repository root.

```powershell
.\.venv\Scripts\python.exe main.py cluster sensitivity --comparison-report '<path-to-comparison-report.json>'
```

The command verifies the input fingerprints and the fit and scoring row IDs. It
reuses the same 8,000 training bookings and 3,000-row silhouette sample. It tests
each selected method and the best tuned K-Means alternative, using the settings
recorded in the comparison report. A successful run prints a directory under
`tmp/clustering-sensitivity` containing `report.json`, `sensitivity.csv`,
`cluster_profiles.csv`, and `sensitivity.png`.

## Six controlled variants

| Base geometry | Babies weight in squared distance | Purpose |
|---|---|---|
| Original | 1, 0.25, 0 | Reproduce the benchmark geometry, then reduce and remove the direct contribution of `Babies`. |
| Balanced | 1, 0.25, 0 | Repeat the ablation after clipping standardized counts and reducing the influence of high-variance feature blocks. |

The balanced geometry clips the standardized lead time, stay length, and party
counts at ±3. It then measures the expected squared distance of two independent
training draws as twice the sum of the block's column variances. The blocks are timing, party,
seasonality, and booking context. Each contribution is capped at 2, the expected
squared distance of one standardized numerical feature across independent rows.
The rule only downweights blocks. Block weights are fitted once on the common
training sample and reused across all three `Babies` settings. Zero weight
leaves a constant coordinate, so `Babies` contributes zero distance in every
method. All bookings remain in the sample.

K-Prototypes keeps native categorical values and multiplies its fitted `gamma`
by the booking-context weight in the balanced variants. DBSCAN keeps its
selected `min_samples` and rescales `eps` by the ratio of variant to reference
95th-percentile training neighbor distances to account for distance units.
Effective settings are recorded for every fit.

## Reading the results

- Score every partition in two fixed evaluation geometries. The first is the
  original reference encoding and the second has zero weight on `Babies`. A
  partition's rank can change between the two views when it is driven by that
  variable. Coverage-adjusted scoring follows the Step 3 protocol.
- Record cluster sizes, coverage, and profiles in booking units. Measure the
  overlap between every partition's closest cluster and the `Babies > 0` rule
  using precision, recall, and Jaccard overlap. An overlap of 1 means the rule
  reproduces that cluster exactly on the study sample.
- Compare each variant with its own unmodified fit using adjusted Rand index.
  Report agreement with noise included, plus agreement and coverage among
  bookings assigned in both fits. These are checks on feature sensitivity on
  fixed rows. Resample and arrival-period stability are evaluated in the next step.
- For algorithms with a prediction method, assess both fixed geometries on the
  full validation set and bookings with unseen training feature combinations.
  Validation records are only transformed and scored. This study uses no
  outcomes and leaves the supervised holdout outside the analysis.

## Results

Open the report and sensitivity table from the regenerated run. Compare the cluster sizes, assignment coverage, and agreement across variants.
