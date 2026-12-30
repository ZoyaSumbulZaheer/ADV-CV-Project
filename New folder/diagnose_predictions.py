
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

FILES = {
    "Baseline": "outputs_pilot/baseline/predictions_val.csv",
    "FreqDebias": "outputs_pilot/freqdebias/predictions_val.csv",
}


def evaluate_threshold(y, scores, threshold):
    predictions = (scores >= threshold).astype(int)

    return (
        accuracy_score(y, predictions),
        confusion_matrix(y, predictions)
    )


for model_name, file_path in FILES.items():

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    df = pd.read_csv(file_path)

    y = df["label"].to_numpy()
    scores = df["fake_probability"].to_numpy()

    print("Frames:", len(df))
    print("AUC:", roc_auc_score(y, scores))

    print("\nOverall probability statistics:")
    print(pd.Series(scores).describe())

    print("\nProbability statistics by actual class:")
    for label, name in [(0, "REAL"), (1, "FAKE")]:

        class_scores = scores[y == label]

        print(f"\n{name}:")
        print("Mean:", np.mean(class_scores))
        print("Median:", np.median(class_scores))
        print("Min:", np.min(class_scores))
        print("Max:", np.max(class_scores))
        print("Quantiles:")
        print(np.quantile(
            class_scores,
            [0.10, 0.25, 0.50, 0.75, 0.90]
        ))

    # Default threshold
    accuracy, cm = evaluate_threshold(y, scores, 0.5)

    print("\nDefault threshold = 0.50")
    print("Accuracy:", accuracy)
    print("Confusion matrix:")
    print(cm)

    # Best threshold by Youden's J statistic.
    fpr, tpr, thresholds = roc_curve(y, scores)

    j_scores = tpr - fpr
    best_index = np.argmax(j_scores)
    best_threshold = thresholds[best_index]

    accuracy, cm = evaluate_threshold(
        y, scores, best_threshold
    )

    print("\nYouden threshold (diagnostic only):")
    print("Threshold:", best_threshold)
    print("Accuracy:", accuracy)
    print("Confusion matrix:")
    print(cm)

    print("\nClassification report at Youden threshold:")
    predictions = (scores >= best_threshold).astype(int)

    print(classification_report(
        y,
        predictions,
        target_names=["REAL", "FAKE"],
        zero_division=0
    ))
