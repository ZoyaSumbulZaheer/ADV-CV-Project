
"""Evaluate Baseline and FreqDebias on the independent clean test set."""

import argparse
from pathlib import Path

import yaml
import torch
import pandas as pd

from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from freqdebias.model import FreqDebiasNet
from freqdebias.data import FaceFrameDataset


def load_model(checkpoint_path, cfg, device, model_name):
    """Load a trained checkpoint and verify architecture compatibility."""

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"{model_name} checkpoint not found: {checkpoint_path}"
        )

    model = FreqDebiasNet(
        pretrained=False,
        vmf_dim=cfg["freqdebias"]["vmf_dim"],
        imagenet_weights_path=None,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    # Both v2 checkpoints were verified to contain all 302 model tensors.
    model.load_state_dict(checkpoint["model"], strict=True)

    model.to(device)
    model.eval()

    print(f"\nLoaded {model_name}")
    print("Checkpoint:", checkpoint_path)
    print("Best epoch:", checkpoint.get("epoch", "unknown"))
    print("Model tensors:", len(checkpoint["model"]))

    return model


def calculate_metrics(predictions):
    """Calculate frame-level and video-level classification metrics."""

    df = predictions.copy()

    if df.empty:
        raise ValueError("No predictions were supplied.")

    # Frame-level metrics.
    y = df["label"].astype(int)
    p = df["fake_probability"].astype(float)

    frame_auc = roc_auc_score(y, p)
    frame_ap = average_precision_score(y, p)
    frame_pred = (p >= 0.5).astype(int)

    frame_accuracy = accuracy_score(y, frame_pred)
    frame_precision = precision_score(
        y, frame_pred, zero_division=0
    )
    frame_recall = recall_score(
        y, frame_pred, zero_division=0
    )
    frame_f1 = f1_score(
        y, frame_pred, zero_division=0
    )

    # All frames belonging to the same video are grouped together.
    df["video"] = df["path"].apply(
        lambda path: str(Path(path).parent)
    )

    label_counts = df.groupby("video")["label"].nunique()

    if (label_counts > 1).any():
        raise ValueError("A video has inconsistent frame labels.")

    video_df = df.groupby("video").agg(
        label=("label", "first"),
        fake_probability=("fake_probability", "mean"),
        frame_count=("label", "size"),
    ).reset_index()

    # Video-level metrics.
    vy = video_df["label"].astype(int)
    vp = video_df["fake_probability"].astype(float)
    video_pred = (vp >= 0.5).astype(int)

    video_auc = roc_auc_score(vy, vp)
    video_ap = average_precision_score(vy, vp)

    video_accuracy = accuracy_score(vy, video_pred)
    video_precision = precision_score(
        vy, video_pred, zero_division=0
    )
    video_recall = recall_score(
        vy, video_pred, zero_division=0
    )
    video_f1 = f1_score(
        vy, video_pred, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        vy,
        video_pred,
        labels=[0, 1],
    ).ravel()

    real_recall = tn / max(tn + fp, 1)
    fake_recall = tp / max(tp + fn, 1)

    return {
        "frames": len(df),
        "videos": len(video_df),

        "frame_auc": frame_auc,
        "frame_ap": frame_ap,
        "frame_accuracy": frame_accuracy,
        "frame_precision": frame_precision,
        "frame_recall": frame_recall,
        "frame_f1": frame_f1,

        "video_auc": video_auc,
        "video_ap": video_ap,
        "video_accuracy": video_accuracy,
        "video_precision": video_precision,
        "video_recall": video_recall,
        "video_f1": video_f1,

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),

        "real_recall": real_recall,
        "fake_recall": fake_recall,
    }, video_df


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/freqdebias_700_v2.yaml",
    )

    parser.add_argument(
        "--baseline",
        default=(
            "outputs_700_8frames_v2/corrected_v2/"
            "baseline/best.pt"
        ),
    )

    parser.add_argument(
        "--freqdebias",
        default=(
            "outputs_700_8frames_v2/corrected_v2/"
            "freqdebias/best.pt"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default=(
            "outputs_700_8frames_v2/corrected_v2/"
            "test_evaluation"
        ),
    )

    args = parser.parse_args()

    # Load configuration.
    with open(args.config, "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    device_name = cfg.get("device", "cpu")

    device = torch.device(
        device_name
        if device_name == "cpu" or torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    # Reproducibility.
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # Load the independent TEST dataset.
    dataset = FaceFrameDataset(
        cfg["data_root"],
        split="test",
        image_size=cfg["image_size"],
        train=False,
    )

    if len(dataset) == 0:
        raise RuntimeError("The test dataset is empty.")

    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg.get("num_workers", 0),
        pin_memory=(
            bool(cfg.get("pin_memory", False))
            and device.type == "cuda"
        ),
    )

    print("\nTest frames:", len(dataset))
    print("Test batches:", len(loader))

    # Load both verified v2 checkpoints.
    models = {
        "Baseline": load_model(
            args.baseline,
            cfg,
            device,
            "Baseline",
        ),
        "FreqDebias": load_model(
            args.freqdebias,
            cfg,
            device,
            "FreqDebias",
        ),
    }

    # Confirm both models receive the same test images.
    all_predictions = []

    print("\nStarting clean test evaluation.")

    for batch_index, (images, labels, paths) in enumerate(loader):

        images = images.to(device)
        labels_list = labels.tolist()

        with torch.inference_mode():

            for model_name, model in models.items():

                logits = model(images)
                probabilities = torch.softmax(
                    logits, dim=1
                )[:, 1]

                probabilities = probabilities.cpu().tolist()

                for path, label, probability in zip(
                    paths,
                    labels_list,
                    probabilities,
                ):
                    all_predictions.append({
                        "model": model_name,
                        "split": "test",
                        "path": str(path),
                        "label": int(label),
                        "fake_probability": float(probability),
                    })

        if (batch_index + 1) % 25 == 0:
            print(
                f"Processed batches: "
                f"{batch_index + 1}/{len(loader)}"
            )

    predictions_df = pd.DataFrame(all_predictions)

    # Verify that the two models were evaluated on identical samples.
    baseline_paths = set(
        predictions_df[
            predictions_df["model"] == "Baseline"
        ]["path"]
    )

    freqdebias_paths = set(
        predictions_df[
            predictions_df["model"] == "FreqDebias"
        ]["path"]
    )

    if baseline_paths != freqdebias_paths:
        raise RuntimeError(
            "Baseline and FreqDebias were not evaluated "
            "on identical test frames."
        )

    if len(baseline_paths) != len(dataset):
        raise RuntimeError(
            "Prediction count does not match test dataset size."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_rows = []
    video_predictions = []

    for model_name in models:

        model_df = predictions_df[
            predictions_df["model"] == model_name
        ].copy()

        metrics, video_df = calculate_metrics(model_df)

        metrics_rows.append({
            "model": model_name,
            "split": "test",
            **metrics,
        })

        video_df.insert(0, "model", model_name)
        video_predictions.append(video_df)

        print("\n" + "=" * 60)
        print(model_name)
        print("=" * 60)

        print("Frames:", metrics["frames"])
        print("Videos:", metrics["videos"])

        print("\nFrame-level:")
        print("AUC:", round(metrics["frame_auc"], 6))
        print("AP:", round(metrics["frame_ap"], 6))
        print("Accuracy:", round(metrics["frame_accuracy"], 6))
        print("F1:", round(metrics["frame_f1"], 6))

        print("\nVideo-level:")
        print("AUC:", round(metrics["video_auc"], 6))
        print("AP:", round(metrics["video_ap"], 6))
        print("Accuracy:", round(metrics["video_accuracy"], 6))
        print("Precision:", round(metrics["video_precision"], 6))
        print("Recall:", round(metrics["video_recall"], 6))
        print("F1:", round(metrics["video_f1"], 6))

        print("\nVideo confusion matrix:")
        print("[[TN, FP], [FN, TP]]")
        print([
            [metrics["tn"], metrics["fp"]],
            [metrics["fn"], metrics["tp"]],
        ])

        print("Real recall:", round(metrics["real_recall"], 6))
        print("Fake recall:", round(metrics["fake_recall"], 6))

    # Save all outputs.
    predictions_df.to_csv(
        output_dir / "test_frame_predictions.csv",
        index=False,
    )

    pd.DataFrame(metrics_rows).to_csv(
        output_dir / "test_metrics.csv",
        index=False,
    )

    pd.concat(video_predictions, ignore_index=True).to_csv(
        output_dir / "test_video_predictions.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("CLEAN TEST EVALUATION COMPLETED")
    print("=" * 60)

    print("Results directory:", output_dir)
    print("Frame predictions: test_frame_predictions.csv")
    print("Video predictions: test_video_predictions.csv")
    print("Metrics: test_metrics.csv")


if __name__ == "__main__":
    main()
