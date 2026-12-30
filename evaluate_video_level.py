
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
    accuracy_score,
)


def calculate_eer(labels, scores):
    """Calculate EER by interpolating where FPR and FNR intersect."""
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1.0 - tpr

    difference = fpr - fnr
    crossing = np.where(np.diff(np.sign(difference)) != 0)[0]

    if len(crossing) == 0:
        index = int(np.argmin(np.abs(difference)))
        return float((fpr[index] + fnr[index]) / 2.0)

    i = crossing[0]
    x1, x2 = difference[i], difference[i + 1]
    weight = 0.0 if x2 == x1 else -x1 / (x2 - x1)

    eer_fpr = fpr[i] + weight * (fpr[i + 1] - fpr[i])
    eer_fnr = fnr[i] + weight * (fnr[i + 1] - fnr[i])

    return float((eer_fpr + eer_fnr) / 2.0)


def evaluate_csv(csv_path, model_name, output_dir, expected_frames=8):
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    required_columns = {"path", "label", "fake_probability"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{csv_path} is missing required columns: {sorted(missing)}"
        )

    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)
    df["fake_probability"] = pd.to_numeric(
        df["fake_probability"], errors="raise"
    )

    if not df["label"].isin([0, 1]).all():
        raise ValueError("Labels must be 0 (real) or 1 (fake).")

    if not np.isfinite(df["fake_probability"]).all():
        raise ValueError("Prediction probabilities contain NaN or infinity.")

    if not df["fake_probability"].between(0, 1).all():
        raise ValueError("Fake probabilities must be between 0 and 1.")

    # The parent directory of frame_XX.jpg identifies its video.
    df["video_id"] = df["path"].apply(
        lambda p: Path(str(p).replace("\\", "/")).parent.as_posix()
    )

    # Each video must have one consistent label.
    label_counts = df.groupby("video_id")["label"].nunique()
    if (label_counts != 1).any():
        raise ValueError("At least one video has inconsistent frame labels.")

    # Average the eight frame-level fake probabilities per video.
    video_df = (
        df.groupby("video_id")
        .agg(
            label=("label", "first"),
            fake_probability=("fake_probability", "mean"),
            frame_count=("fake_probability", "size"),
        )
        .reset_index()
    )

    wrong_counts = video_df[video_df["frame_count"] != expected_frames]
    if not wrong_counts.empty:
        raise ValueError(
            f"{len(wrong_counts)} videos do not have exactly "
            f"{expected_frames} frames. Check the CSV."
        )

    y_true = video_df["label"].to_numpy()
    y_score = video_df["fake_probability"].to_numpy()
    y_pred = (y_score >= 0.5).astype(int)

    if len(np.unique(y_true)) != 2:
        raise ValueError("Both real and fake videos are required for AUC.")

    auc = roc_auc_score(y_true, y_score)
    eer = calculate_eer(y_true, y_score)
    accuracy = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["real", "fake"],
        zero_division=0,
        output_dict=True,
    )

    video_df.insert(0, "model", model_name)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    safe_name = (
        model_name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
    )

    prediction_path = output_dir / f"{safe_name}_video_predictions.csv"
    video_df.to_csv(prediction_path, index=False)

    results = {
        "model": model_name,
        "source_csv": str(csv_path),
        "number_of_videos": int(len(video_df)),
        "number_of_real_videos": int((y_true == 0).sum()),
        "number_of_fake_videos": int((y_true == 1).sum()),
        "frames_per_video": expected_frames,
        "video_level_auc": float(auc),
        "video_level_eer": float(eer),
        "accuracy_at_0.5": float(accuracy),
        "confusion_matrix_real_fake": cm.tolist(),
        "classification_report": report,
        "mean_fake_probability_real_videos": float(y_score[y_true == 0].mean()),
        "mean_fake_probability_fake_videos": float(y_score[y_true == 1].mean()),
        "video_predictions_csv": str(prediction_path),
    }

    print(f"\n{'=' * 60}")
    print(f"VIDEO-LEVEL RESULTS: {model_name}")
    print(f"{'=' * 60}")
    print(f"Videos: {len(video_df)}")
    print(f"Real videos: {(y_true == 0).sum()}")
    print(f"Fake videos: {(y_true == 1).sum()}")
    print(f"Video-level AUC: {auc:.6f}")
    print(f"Video-level EER: {eer:.6f}")
    print(f"Accuracy at threshold 0.5: {accuracy:.4f}")
    print("Confusion matrix [real, fake]:")
    print(cm)
    print("Classification report:")
    print(classification_report(
        y_true, y_pred,
        labels=[0, 1],
        target_names=["real", "fake"],
        zero_division=0,
    ))
    print(
        "Mean fake probability for real videos: "
        f"{y_score[y_true == 0].mean():.6f}"
    )
    print(
        "Mean fake probability for fake videos: "
        f"{y_score[y_true == 1].mean():.6f}"
    )
    print(f"Saved: {prediction_path}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate frame predictions into video-level metrics."
    )
    parser.add_argument(
        "--baseline",
        default="outputs_700_8frames/baseline/predictions_val.csv",
    )
    parser.add_argument(
        "--freq-best",
        default="outputs_700_8frames/freqdebias/predictions_best_epoch1.csv",
    )
    parser.add_argument(
        "--freq-last",
        default="outputs_700_8frames/freqdebias/predictions_epoch19.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs_700_8frames/video_level",
    )
    parser.add_argument("--frames-per-video", type=int, default=8)

    args = parser.parse_args()

    experiments = [
        (args.baseline, "Baseline"),
        (args.freq_best, "FreqDebias Epoch 1"),
        (args.freq_last, "FreqDebias Epoch 19"),
    ]

    all_results = []

    for csv_path, model_name in experiments:
        result = evaluate_csv(
            csv_path,
            model_name,
            args.output_dir,
            expected_frames=args.frames_per_video,
        )
        all_results.append(result)

    summary = []
    for result in all_results:
        summary.append({
            "model": result["model"],
            "videos": result["number_of_videos"],
            "AUC": result["video_level_auc"],
            "EER": result["video_level_eer"],
            "accuracy_at_0.5": result["accuracy_at_0.5"],
            "real_video_mean_fake_probability":
                result["mean_fake_probability_real_videos"],
            "fake_video_mean_fake_probability":
                result["mean_fake_probability_fake_videos"],
        })

    summary_df = pd.DataFrame(summary)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = output_dir / "comparison_summary.csv"
    summary_json = output_dir / "comparison_summary.json"

    summary_df.to_csv(summary_csv, index=False)
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 60)
    print("FINAL VIDEO-LEVEL COMPARISON")
    print("=" * 60)
    print(summary_df.to_string(index=False))
    print(f"\nSaved comparison: {summary_csv}")
    print(f"Saved detailed metrics: {summary_json}")


if __name__ == "__main__":
    main()
