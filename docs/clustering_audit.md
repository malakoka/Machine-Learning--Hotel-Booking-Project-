# K-Means audit

Run `python main.py analyze`, then `python main.py cluster baseline`, then
`python main.py cluster audit` in the pinned environment. See the root README for
PowerShell setup commands. The audit's default protocol is:

1. Keep the original training records and fit one fresh clustering preprocessor
   on them. Do not refit it on validation or on the supervised test set.
2. Fit k=1..12 for initialization seeds 42,7,21,84,123. For each fit use
   `init='k-means++', n_init=10, max_iter=300, tol=1e-4, algorithm='lloyd'`.
   k=1 supplies the beginning of the inertia curve; silhouette and DB are
   undefined there and are left blank.
3. Score all k>=2 fits using one shared seeded 3,000-row uniform silhouette
   sample (seed 42); compute Davies–Bouldin on all training rows in all 33
   features. Save every count, seed, score, size, inertia and fitting time.
4. For the seed-42 fits, repeat silhouette with sampling seeds 43 and 44.
   These overlapping samples give a sensitivity check, not independent
   confidence intervals or exact full-data silhouettes.
5. Compare cluster assignments across initialization seeds using adjusted Rand
   index (ARI). Here both inputs to ARI are **cluster labels**, never cancellation
   targets. ARI=1 means identical grouping up to arbitrary label names.
   [Official ARI definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html).
6. Calculate a clearly labelled visual elbow aid for ranges 1..6, 1..8, 1..10
   and 1..12: normalize both axes to [0,1] and find the largest vertical gap
   below the endpoint chord. This simple, range-dependent heuristic is **not**
   Kneedle and does not certify a true count. For the general elbow idea, see
   [Yellowbrick's official explanation](https://www.scikit-yb.org/en/latest/api/cluster/elbow.html).
7. Because k=4 has competing solutions at n_init=10, make a targeted comparison
   of n_init=10 versus 50 for k=3/4 across the same five fit seeds. K-Means
   retains the restart with the lowest inertia, not the highest silhouette.
   [Official n_init behavior](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html).
8. For k=3/4, refit preprocessing and centres on each of three seeded 80%
   training subsets (44,744 bookings, seeds 101,102,103), with n_init=10. Assign
   all training records and compare with the corresponding full-training,
   seed-42 reference. This checks sensitivity to those particular perturbations;
   it is not an unseen-data evaluation or a complete stability study.
9. Inspect the original k=4 profiles in natural units, including babies and
   extreme counts. Plot per-booking sample silhouettes for k=2,3,4.

Run `python main.py cluster audit` after the baseline. Read the regenerated tables and plots under `outputs/clustering/audit/`. Compare the count range, initialization seeds, and subsamples before interpreting the preferred cluster count.
