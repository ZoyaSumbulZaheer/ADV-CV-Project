
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
)

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path("outputs_700_8frames")

INPUT_FILES = {
    "Baseline": BASE_DIR / "baseline" / "predictions_val.csv",
    "FreqDebias Epoch 1": (
        BASE_DIR / "freqdebias" / "predictions_best_epoch1.csv"
    ),
    "FreqDebias Epoch 19": (
        BASE_DIR / "freqdebias" / "predictions_epoch19.csv"
    ),
}

OUTPUT_DIR = BASE_DIR / "prediction_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_FRAMES_PER_VIDEO = 8

# ---------------------------------------------------------
# LOAD AND AGGREGATE FRAME PREDICTIONS TO VIDEO LEVEL
# ---------------------------------------------------------

def load_video_predictions(csv_path, model_name):
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {csv_path}"
        )

    df = pd.read_csv(csv_path)

    required_columns = {"path", "label", "fake_probability"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{csv_path} is missing columns: {missing}"
        )

    df["label"] = pd.to_numeric(df["label"], errors="raise")
    df["fake_probability"] = pd.to_numeric(
        df["fake_probability"], errors="raise"
    )

    if not df["label"].isin([0, 1]).all():
        raise ValueError("Labels must be 0 (real) or 1 (fake).")

    if not df["fake_probability"].between(0, 1).all():
        raise ValueError("Probabilities must be between 0 and 1.")

    # Each video is identified by its category folder + video folder.
    # Example:
    # val/real/original/006/frame_00.jpg
    # video key = original/006
    parent_paths = df["path"].astype(str).apply(
        lambda p: Path(p.replace("\\", "/")).parent
    )

    df["video_id"] = parent_paths.apply(
        lambda p: f"{p.parent.name}/{p.name}"
    )

    # A video must not contain inconsistent labels.
    label_counts = df.groupby("video_id")["label"].nunique()

    if (label_counts > 1).any():
        raise ValueError(
            "At least one video has inconsistent frame labels."
        )

    grouped = df.groupby("video_id", as_index=False).agg(
        label=("label", "first"),
        fake_probability=("fake_probability", "mean"),
        frame_count=("fake_probability", "size"),
    )

    incorrect = grouped[
        grouped["frame_count"] != EXPECTED_FRAMES_PER_VIDEO
    ]

    if not incorrect.empty:
        print(
            f"WARNING: {len(incorrect)} videos do not have "
            f"{EXPECTED_FRAMES_PER_VIDEO} frames."
        )
        print(incorrect.head(10).to_string(index=False))

    grouped["model"] = model_name

    return grouped


# ---------------------------------------------------------
# METRICS
# ---------------------------------------------------------

def calculate_eer(y_true, scores):
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    fnr = 1 - tpr

    index = np.nanargmin(np.abs(fpr - fnr))

    return float((fpr[index] + fnr[index]) / 2)


def calculate_metrics(y_true, scores, threshold):
    predictions = (scores >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "precision_real": float(
            precision_score(
                y_true, predictions, pos_label=0, zero_division=0
            )
        ),
        "recall_real": float(
            recall_score(
                y_true, predictions, pos_label=0, zero_division=0
            )
        ),
        "f1_real": float(
            f1_score(
                y_true, predictions, pos_label=0, zero_division=0
            )
        ),
        "precision_fake": float(
            precision_score(
                y_true, predictions, pos_label=1, zero_division=0
            )
        ),
        "recall_fake": float(
            recall_score(
                y_true, predictions, pos_label=1, zero_division=0
            )
        ),
        "f1_fake": float(
            f1_score(
                y_true, predictions, pos_label=1, zero_division=0
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).tolist(),
    }


# ---------------------------------------------------------
# LOAD ALL THREE MODELS
# ---------------------------------------------------------

all_predictions = []
summary = {}

for model_name, csv_path in INPUT_FILES.items():
    print("\n" + "=" * 65)
    print(f"ANALYZING: {model_name}")
    print("=" * 65)

    video_df = load_video_predictions(csv_path, model_name)

    y_true = video_df["label"].to_numpy(dtype=int)
    scores = video_df["fake_probability"].to_numpy(dtype=float)

    if len(np.unique(y_true)) != 2:
        raise ValueError(
            f"{model_name}: validation data must contain both classes."
        )

    auc = roc_auc_score(y_true, scores)
    ap = average_precision_score(y_true, scores)
    eer = calculate_eer(y_true, scores)

    # Youden's J = sensitivity + specificity - 1.
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    valid = np.isfinite(thresholds)

    j_scores = tpr[valid] - fpr[valid]
    valid_thresholds = thresholds[valid]

    best_index = int(np.argmax(j_scores))
    best_threshold = float(valid_thresholds[best_index])

    metrics_05 = calculate_metrics(y_true, scores, 0.5)
    metrics_youden = calculate_metrics(
        y_true, scores, best_threshold
    )

    real_scores = scores[y_true == 0]
    fake_scores = scores[y_true == 1]

    result = {
        "model": model_name,
        "videos": int(len(video_df)),
        "real_videos": int((y_true == 0).sum()),
        "fake_videos": int((y_true == 1).sum()),
        "auc": float(auc),
        "average_precision": float(ap),
        "eer": float(eer),
        "mean_real_fake_probability": float(real_scores.mean()),
        "std_real_fake_probability": float(real_scores.std()),
        "mean_fake_fake_probability": float(fake_scores.mean()),
        "std_fake_fake_probability": float(fake_scores.std()),
        "metrics_at_0.5": metrics_05,
        "metrics_at_youden_threshold": metrics_youden,
        "youden_j": float(j_scores[best_index]),
    }

    summary[model_name] = result
    all_predictions.append(video_df)

    print(f"Videos: {len(video_df)}")
    print(f"Real videos: {(y_true == 0).sum()}")
    print(f"Fake videos: {(y_true == 1).sum()}")
    print(f"ROC-AUC: {auc:.6f}")
    print(f"PR-AUC (Average Precision): {ap:.6f}")
    print(f"EER: {eer:.6f}")

    print("\nScore distributions:")
    print(f"Real mean: {real_scores.mean():.6f}")
    print(f"Real std:  {real_scores.std():.6f}")
    print(f"Fake mean: {fake_scores.mean():.6f}")
    print(f"Fake std:  {fake_scores.std():.6f}")

    print("\nMetrics at threshold 0.5:")
    print(json.dumps(metrics_05, indent=2))

    print("\nBest Youden threshold (validation diagnostic):")
    print(f"Threshold: {best_threshold:.6f}")
    print(json.dumps(metrics_youden, indent=2))

    print("\nClassification report at Youden threshold:")
    print(
        classification_report(
            y_true,
            (scores >= best_threshold).astype(int),
            labels=[0, 1],
            target_names=["real", "fake"],
            zero_division=0,
        )
    )


# ---------------------------------------------------------
# SAVE TABLES
# ---------------------------------------------------------

combined_df = pd.concat(all_predictions, ignore_index=True)

combined_path = OUTPUT_DIR / "all_video_predictions.csv"
combined_df.to_csv(combined_path, index=False)

summary_path = OUTPUT_DIR / "metrics_summary.json"

with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

table_rows = []

for model_name, result in summary.items():
    table_rows.append({
        "model": model_name,
        "videos": result["videos"],
        "AUC": result["auc"],
        "PR_AUC": result["average_precision"],
        "EER": result["eer"],
        "real_mean_score": result["mean_real_fake_probability"],
        "fake_mean_score": result["mean_fake_fake_probability"],
        "threshold_0.5_accuracy": (
            result["metrics_at_0.5"]["accuracy"]
        ),
        "threshold_0.5_balanced_accuracy": (
            result["metrics_at_0.5"]["balanced_accuracy"]
        ),
        "youden_threshold": (
            result["metrics_at_youden_threshold"]["threshold"]
        ),
        "youden_accuracy": (
            result["metrics_at_youden_threshold"]["accuracy"]
        ),
        "youden_balanced_accuracy": (
            result["metrics_at_youden_threshold"]["balanced_accuracy"]
        ),
    })

summary_df = pd.DataFrame(table_rows)
summary_csv = OUTPUT_DIR / "comparison_summary.csv"
summary_df.to_csv(summary_csv, index=False)

print("\n" + "=" * 65)
print("FINAL COMPARISON")
print("=" * 65)
print(summary_df.to_string(index=False))

# ---------------------------------------------------------
# ROC CURVE
# ---------------------------------------------------------

plt.figure(figsize=(8, 6))

for model_name, video_df in zip(
    INPUT_FILES.keys(), all_predictions
):
    y = video_df["label"].to_numpy(dtype=int)
    scores = video_df["fake_probability"].to_numpy(dtype=float)

    fpr, tpr, _ = roc_curve(y, scores)
    auc = roc_auc_score(y, scores)

    plt.plot(fpr, tpr, label=f"{model_name} (AUC={auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Video-level ROC Curves")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "roc_curves.png", dpi=200)
plt.close()

# ---------------------------------------------------------
# PRECISION-RECALL CURVE
# ---------------------------------------------------------

plt.figure(figsize=(8, 6))

for model_name, video_df in zip(
    INPUT_FILES.keys(), all_predictions
):
    y = video_df["label"].to_numpy(dtype=int)
    scores = video_df["fake_probability"].to_numpy(dtype=float)

    precision, recall, _ = precision_recall_curve(y, scores)
    ap = average_precision_score(y, scores)

    plt.plot(recall, precision, label=f"{model_name} (AP={ap:.3f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Video-level Precision-Recall Curves")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "precision_recall_curves.png", dpi=200)
plt.close()

# ---------------------------------------------------------
# CLASS-WISE SCORE DISTRIBUTIONS
# ---------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)

for ax, (model_name, video_df) in zip(axes, zip(INPUT_FILES.keys(), all_predictions)):
    real_scores = video_df.loc[
        video_df["label"] == 0, "fake_probability"
    ].to_numpy()

    fake_scores = video_df.loc[
        video_df["label"] == 1, "fake_probability"
    ].to_numpy()

    ax.hist(real_scores, bins=15, alpha=0.6, label="Real videos")
    ax.hist(fake_scores, bins=15, alpha=0.6, label="Fake videos")

    ax.set_title(model_name)
    ax.set_xlabel("Predicted fake probability")
    ax.set_xlim(0, 1)
    ax.grid(True)
    ax.legend()

axes[0].set_ylabel("Number of videos")
fig.suptitle("Video-level Fake Probability Distributions")
fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "score_distributions.png",
    dpi=200
)
plt.close(fig)

# ---------------------------------------------------------
# THRESHOLD ANALYSIS
# ---------------------------------------------------------

threshold_values = np.linspace(0.01, 0.99, 99)
threshold_rows = []

for model_name, video_df in zip(
    INPUT_FILES.keys(), all_predictions
):
    y = video_df["label"].to_numpy(dtype=int)
    scores = video_df["fake_probability"].to_numpy(dtype=float)

    for threshold in threshold_values:
        metrics = calculate_metrics(y, scores, threshold)

        threshold_rows.append({
            "model": model_name,
            "threshold": float(threshold),
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "real_recall": metrics["recall_real"],
            "fake_recall": metrics["recall_fake"],
            "real_precision": metrics["precision_real"],
            "fake_precision": metrics["precision_fake"],
        })

threshold_df = pd.DataFrame(threshold_rows)
threshold_df.to_csv(
    OUTPUT_DIR / "threshold_analysis.csv",
    index=False
)

plt.figure(figsize=(9, 6))

for model_name in INPUT_FILES.keys():
    subset = threshold_df[
        threshold_df["model"] == model_name
    ]

    plt.plot(
        subset["threshold"],
        subset["real_recall"],
        label=f"{model_name} - Real recall"
    )

    plt.plot(
        subset["threshold"],
        subset["fake_recall"],
        linestyle="--",
        label=f"{model_name} - Fake recall"
    )

plt.xlabel("Decision threshold")
plt.ylabel("Recall")
plt.title("Recall vs Decision Threshold")
plt.legend(fontsize=8)
plt.grid(True)
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "threshold_recall_curves.png",
    dpi=200
)
plt.close()

print("\nAnalysis completed successfully.")
print(f"Results folder: {OUTPUT_DIR}")
print("\nGenerated files:")
for path in sorted(OUTPUT_DIR.iterdir()):
    print(f" - {path.name}")
