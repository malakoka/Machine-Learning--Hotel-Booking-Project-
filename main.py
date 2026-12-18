"""Command-line entry point for the City Hotel booking project."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

CLASSIFICATION_COMMANDS = {
    "baseline": "Train and evaluate the three baseline classifiers",
    "cv": "Run grouped cross-validation for the baseline classifiers",
    "tune-gnb": "Tune Gaussian Naive Bayes",
    "tune-logistic": "Tune Logistic Regression",
    "tune-rf": "Tune Random Forest",
    "cv-tuned": "Run grouped cross-validation for the tuned classifiers",
    "compare": "Show validation results",
    "compare-cv": "Show cross-validation results",
    "select": "Show model selection",
    "feature-importance": "Analyze Random Forest permutation importance",
    "probability-analysis": "Analyze calibration and decision thresholds",
    "error-analysis": "Analyze errors by booking segment",
    "threshold-stability": "Check the decision threshold across folds",
    "freeze": "Record the selected configuration before test evaluation",
    "final-test": "Evaluate the frozen classifiers on the test set",
    "plot": "Plot baseline results",
    "plot-tuned": "Plot tuned results",
    "plot-cm": "Plot confusion matrices",
    "plot-roc": "Plot ROC curves",
    "plot-search": "Plot tuning results",
}


def configure_classification(parser):
    from src.classification import cancellation_experiments
    from src.inference.predict_cancellation import register_artifact

    actions = parser.add_subparsers(dest="classification_action", title="commands")
    parser.set_defaults(handler=lambda _: cancellation_experiments.dispatch("baseline"))
    for command, help_text in CLASSIFICATION_COMMANDS.items():
        action = actions.add_parser(command, help=help_text)
        action.set_defaults(handler=lambda args: cancellation_experiments.dispatch(args.classification_action))

    pca = actions.add_parser("pca-lda", help="Compare original, PCA and LDA features")
    pca.set_defaults(handler=compare_pca_lda)
    register = actions.add_parser("register", help="Register the fitted classifier for prediction")
    register.set_defaults(handler=lambda _: register_artifact(ROOT))

    predict = actions.add_parser("predict", help="Predict cancellation for bookings from a CSV")
    predict.add_argument("--input", type=Path, required=True, help="CSV with the original booking columns")
    predict.set_defaults(handler=classify_bookings)


def compare_pca_lda(_args):
    from src.classification.pca_lda import run

    run()


def classify_bookings(args):
    import pandas as pd

    from src.features.booking_features import booking_inputs
    from src.inference.predict_cancellation import ClassificationPredictor

    inputs = booking_inputs(pd.read_csv(args.input, dtype="string", keep_default_na=False))
    predictor = ClassificationPredictor(ROOT)
    predictions = [predictor.predict(row) for row in inputs.to_dict(orient="records")]
    print(pd.DataFrame(predictions).to_csv(index=False, lineterminator="\n"), end="")


def configure_clustering(parser):
    from src.clustering import (
        compare_algorithms,
        feature_sensitivity,
        final_segmentation,
        kmeans_audit,
        kmeans_baseline,
        reference_benchmark,
        stability,
    )

    actions = parser.add_subparsers(dest="cluster_action", required=True, title="commands")
    for name, module, help_text in (
        ("baseline", kmeans_baseline, "Run the original K-Means experiment"),
        ("audit", kmeans_audit, "Audit the K-Means cluster count"),
        ("benchmark", reference_benchmark, "Run the K-Means reference benchmark"),
        ("compare", compare_algorithms, "Compare six clustering algorithms"),
        ("sensitivity", feature_sensitivity, "Check the effect of feature weights"),
        ("stability", stability, "Check clusters across seeds, samples and arrival periods"),
    ):
        action = actions.add_parser(name, help=help_text)
        module.configure(action)
        action.set_defaults(handler=lambda args, command=module: command.dispatch(args, ROOT))

    fit = actions.add_parser("fit", help="Fit the selected segmentation on all H2 bookings")
    fit.add_argument("--stability-report", type=Path, required=True)
    fit.add_argument("--output", type=Path, default=final_segmentation.DEFAULT_OUTPUT)

    def fit_segmentation(args):
        directory = final_segmentation.fit_full_h2(ROOT, ROOT / args.output, ROOT / args.stability_report)
        print(f"Final clustering run: {directory}")

    fit.set_defaults(handler=fit_segmentation)

    show = actions.add_parser("show", help="Show the comparison and segment profiles")
    show.add_argument("--run", type=Path, required=True)
    show.set_defaults(handler=show_segmentation)

    predict = actions.add_parser("predict", help="Assign bookings with a saved clustering model")
    predict.add_argument("--run", type=Path, required=True)
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)

    def assign_clusters(args):
        count = final_segmentation.predict_bookings(args.run, args.input, args.output)
        print(f"Assigned {count:,} bookings to clusters: {args.output}")

    predict.set_defaults(handler=assign_clusters)


def show_segmentation(args):
    report = json.loads((args.run / "report.json").read_text(encoding="utf-8"))
    keys = ("scope", "bookings", "parameters", "comparison", "selected_groups", "development_validation")
    print(json.dumps({key: report[key] for key in keys}, indent=2))


def analyze_data(_args):
    from src.preprocessing.prepare_data import run

    run(ROOT)


def configure_regression(parser):
    from src.regression import cli

    cli.configure(parser)
    parser.set_defaults(handler=cli.dispatch)


def configure_app(parser):
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--check", action="store_true", help="Test every feature and artifact, then exit")
    parser.set_defaults(handler=launch_app)


def launch_app(args):
    import run_app

    options = ["--port", str(args.port)] + [flag for flag, on in (("--no-browser", args.no_browser), ("--check", args.check)) if on]
    sys.argv = ["run_app.py", *options]
    run_app.main()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True, title="commands")
    analyze = tasks.add_parser("analyze", help="Prepare H2 data and run exploratory analysis")
    analyze.set_defaults(handler=analyze_data)

    # Load only the requested task. The analysis and clustering modules
    # configure a non-interactive plot backend when imported.
    for name, help_text, configure in (
        ("regression", "Study and predict booking ADR", configure_regression),
        ("classification", "Study and predict booking cancellation", configure_classification),
        ("cluster", "Study and assign booking segments", configure_clustering),
        ("app", "Open the web application", configure_app),
    ):
        task = tasks.add_parser(name, help=help_text)
        if argv[:1] == [name]:
            configure(task)

    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
