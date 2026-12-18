# City Hotel H2 results

These reports cover the regenerated run on 79,330 bookings. The shared partitions contain 55,930 training, 11,887 validation, and 11,513 supervised test bookings. The [project README](../README.md) links to the reproduction commands and task guides.

| Experiment | Main finding | Tables and figures |
|---|---|---|
| ADR regression | Tuned CatBoost was selected by grouped CV (**25.12 RMSE**) and scored **33.57 RMSE**, **13.40 MAE**, and **0.300 R²** on the test set. Tuned Random Forest had the lowest observed test RMSE (**20.57**) after selection had been frozen. | [Model comparison](regression/comparison.csv) · [Test metrics](regression/final_test_metrics.json) · [Comparison plot](regression/model_comparison.png) · [KNN supplement](regression/knn_comparison.csv) · [Standalone CatBoost benchmark](regression/catboost_benchmark_metrics.json) |
| Cancellation | Tuned Random Forest scored **76.44% accuracy**, **0.7263 F1**, and **0.8502 ROC-AUC** on the test set at a **0.50** threshold. | [Baseline and tuned comparison](classification/comparison.csv) · [Test metrics and confusion matrices](classification/final_test_metrics.json) · [ROC curves](classification/roc_curves.png) · [Calibration plot](classification/calibration_curve.png) |
| PCA and LDA | Compared original, PCA, and LDA features with Logistic Regression and Gaussian Naive Bayes. PCA retained **20 components** from 124 encoded features, explaining **95.01%** of training variance. LDA used **one** component. These scores use grouped CV and validation. | [Six-way comparison](pca_lda/comparison.csv) · [Variance table](pca_lda/explained_variance.csv) · [PCA plot](pca_lda/pca_variance.png) · [LDA projection](pca_lda/lda_projection.png) · [Confusion matrices](pca_lda/confusion_matrices.png) |
| Clustering | Compared six algorithms and selected a **three-cluster K-Means** segmentation after stability checks. The full-H2 fit had a **0.1997 silhouette score** in the scoring representation that excludes the number of babies. | [Algorithm comparison](clustering/algorithm_comparison.csv) · [Dendrogram](clustering/agglomerative_dendrogram.png) · [Stability ranking](clustering/stability_ranking.csv) · [Stability plot](clustering/stability.png) · [Final metrics](clustering/final_metrics.csv) · [Segment profiles](clustering/cluster_profiles.csv) · [Segmentation plot](clustering/segmentation_pca.png) |
| Data preparation | The shared split and preprocessing passed all **eight** recorded checks. | [EDA summary](eda/summary.json) · [Feature leakage audit](eda/feature_leakage_audit.csv) · [Verification checks](eda/verification_checks.csv) · [Missing values plot](eda/missing_values.png) · [Distributions](eda/distributions.png) |

## Final booking segments

| Cluster | Bookings | Share | Median lead time | Median stay |
|---|---:|---:|---:|---:|
| 0 | 5,083 | 6.4% | 64 days | 3 nights |
| 1 | 51,680 | 65.1% | 110 days | 3 nights |
| 2 | 22,567 | 28.4% | 13 days | 2 nights |

Cluster 0 is predominantly bookings with children. The two larger groups differ in how far in advance they book. The final segmentation describes all H2 bookings. The supervised test metrics above come from the reserved test partition.
