
"""
Zero-shot Celeb-DF v2 external evaluation.

Models:
  1. Original FreqDebias
  2. Frozen-BN CP-NACR

Evaluation:
  - Clean condition: one evaluation
  - 9 corruption conditions
  - 5 independent corruption realizations per condition
  - Identical corrupted batches supplied to both models
  - Frame-level and video-level metrics
  - No training or fine-tuning
"""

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
from freqdebias.corruptions import apply_corruption, SEVERITY_LEVELS


CORRUPTION_SEEDS = [20261220, 20261221, 20261222, 20261223, 20261224]


def load_model(checkpoint_path, cfg, device, model_name):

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

    if "model" not in checkpoint:
        raise KeyError(
            f"'model' state dictionary missing in {checkpoint_path}"
        )

    model.load_state_dict(
        checkpoint["model"],
        strict=True,
    )

    model.to(device)
    model.eval()

    print(f"\nLoaded {model_name}")
    print("Checkpoint:", checkpoint_path)
    print("Best epoch:", checkpoint.get("epoch", "unknown"))
    print("Model tensors:", len(checkpoint["model"]))
    print("Strict loading: passed")

    return model


def calculate_metrics(df):

    if df.empty:
        raise ValueError("No predictions available.")

    df = df.copy()

    y = df["label"].astype(int)
    p = df["fake_probability"].astype(float)

    if set(y.unique()) != {0, 1}:
        raise ValueError(
            "Both real (0) and fake (1) labels must be present."
        )

    frame_pred = (p >= 0.5).astype(int)

    frame_auc = roc_auc_score(y, p)
    frame_ap = average_precision_score(y, p)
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

    # Each frame is stored inside:
    # real/category/video_id/frame_XX.jpg
    # or
    # fake/category/video_id/frame_XX.jpg
    #
    # The parent directory uniquely identifies the video.

    df["video"] = df["path"].apply(
        lambda path: str(Path(path).parent)
    )

    label_counts = df.groupby("video")["label"].nunique()

    if (label_counts > 1).any():
        raise ValueError(
            "A video has inconsistent frame labels."
        )

    video_df = df.groupby("video").agg(
        label=("label", "first"),
        fake_probability=("fake_probability", "mean"),
        frame_count=("label", "size"),
    ).reset_index()

    vy = video_df["label"].astype(int)
    vp = video_df["fake_probability"].astype(float)

    if set(vy.unique()) != {0, 1}:
        raise ValueError(
            "Both real and fake videos must be present."
        )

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
        vy, video_pred, labels=[0, 1]
    ).ravel()

    # Every video should contribute exactly 8 frames.
    frame_counts = video_df["frame_count"]

    return {
        "frames": len(df),
        "videos": len(video_df),

        "videos_with_8_frames": int(
            (frame_counts == 8).sum()
        ),

        "videos_with_unexpected_frame_count": int(
            (frame_counts != 8).sum()
        ),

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

        "real_recall": tn / max(tn + fp, 1),
        "fake_recall": tp / max(tp + fn, 1),
    }


def save_results(predictions, metrics, output_dir):

    output_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = (
        output_dir / "celebdf_zero_shot_predictions.csv"
    )

    metrics_path = (
        output_dir / "celebdf_zero_shot_metrics.csv"
    )

    pd.DataFrame(predictions).to_csv(
        predictions_path,
        index=False,
    )

    pd.DataFrame(metrics).to_csv(
        metrics_path,
        index=False,
    )

    return predictions_path, metrics_path


def evaluate_condition(
    loader,
    models,
    device,
    corruption,
    severity,
    seed,
):
    """
    Evaluate both models on exactly the same input batches.

    For noisy conditions, corruption is generated once per batch
    and then shared by both models.
    """

    condition_records = []

    for batch_index, (images, labels, paths) in enumerate(loader):

        images = images.to(device)
        labels_list = labels.tolist()

        if corruption == "clean":

            evaluation_images = images

        else:

            evaluation_images = apply_corruption(
                images,
                corruption=corruption,
                severity=severity,
                seed=seed + batch_index,
            )

        with torch.inference_mode():

            for model_name, model in models.items():

                logits = model(evaluation_images)

                probabilities = torch.softmax(
                    logits, dim=1
                )[:, 1].cpu().tolist()

                for path, label, probability in zip(
                    paths,
                    labels_list,
                    probabilities,
                ):

                    condition_records.append({
                        "model": model_name,
                        "split": "external_test",
                        "corruption": corruption,
                        "severity": severity,
                        "seed": seed,
                        "path": str(path),
                        "label": int(label),
                        "fake_probability": float(probability),
                    })

        if (batch_index + 1) % 50 == 0:

            print(
                f"Processed batches: "
                f"{batch_index + 1}/{len(loader)}"
            )

    return condition_records


def create_seed_summary(metrics_df):

    noisy = metrics_df[
        metrics_df["corruption"] != "clean"
    ].copy()

    if noisy.empty:
        return pd.DataFrame()

    numeric_columns = [
        "frame_auc",
        "frame_ap",
        "frame_accuracy",
        "video_auc",
        "video_ap",
        "video_accuracy",
        "video_precision",
        "video_recall",
        "video_f1",
        "real_recall",
        "fake_recall",
    ]

    grouped = noisy.groupby(
        ["model", "corruption", "severity"]
    )[numeric_columns].agg(["mean", "std"])

    grouped.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in grouped.columns
    ]

    return grouped.reset_index()


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Zero-shot clean and multi-seed noise evaluation "
            "on Celeb-DF v2."
        )
    )

    parser.add_argument(
        "--config",
        default="configs/freqdebias_700_v2_cpnacr.yaml",
    )

    parser.add_argument(
        "--freqdebias",
        default=(
            "outputs_700_8frames_v2/corrected_v2/"
            "freqdebias/best.pt"
        ),
    )

    parser.add_argument(
        "--frozen-bn-cpnacr",
        default=(
            "outputs_700_8frames_v2_cpnacr/"
            "frozen_bn_v1/cp_nacr/best.pt"
        ),
    )

    parser.add_argument(
        "--data-root",
        default="data/celebdf_processed_8frames",
    )

    parser.add_argument(
        "--output-dir",
        default=(
            "outputs_celebdf_v2_external_test/"
            "freqdebias_vs_frozen_bn_cpnacr"
        ),
    )

    args = parser.parse_args()

    # --------------------------------------------------
    # Configuration and device
    # --------------------------------------------------

    with open(args.config, "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    device_name = cfg.get("device", "cpu")

    device = torch.device(
        device_name
        if device_name == "cpu" or torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 70)
    print("CELEB-DF V2 ZERO-SHOT EXTERNAL EVALUATION")
    print("=" * 70)

    print("Device:", device)
    print("Data root:", args.data_root)
    print("Corruption seeds:", CORRUPTION_SEEDS)

    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # --------------------------------------------------
    # Load external test dataset
    # --------------------------------------------------

    dataset = FaceFrameDataset(
        args.data_root,
        split="test",
        image_size=cfg["image_size"],
        train=False,
    )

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

    print("\nDataset information")
    print("-------------------")
    print("Test frames:", len(dataset))
    print("Test batches:", len(loader))

    if len(dataset) != 4144:
        raise ValueError(
            f"Expected 4144 frames, found {len(dataset)}. "
            "Check the Celeb-DF preprocessing output."
        )

    # --------------------------------------------------
    # Load the two existing models
    # --------------------------------------------------

    models = {
        "FreqDebias": load_model(
            args.freqdebias,
            cfg,
            device,
            "Original FreqDebias",
        ),

        "Frozen-BN CP-NACR": load_model(
            args.frozen_bn_cpnacr,
            cfg,
            device,
            "Frozen-BN CP-NACR",
        ),
    }

    # --------------------------------------------------
    # Prepare output
    # --------------------------------------------------

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_predictions = []
    all_metrics = []

    total_conditions = (
        1 + len(SEVERITY_LEVELS) * len(CORRUPTION_SEEDS)
    )

    print("\nEvaluation plan")
    print("---------------")
    print("Models:", list(models.keys()))
    print("Clean evaluations: 1 per model")
    print("Noise types:", list(SEVERITY_LEVELS.keys()))
    print("Corruption seeds:", len(CORRUPTION_SEEDS))
    print("Total condition/seed evaluations:", total_conditions)
    print("Output directory:", output_dir)

    # --------------------------------------------------
    # Clean evaluation (once)
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("CLEAN EXTERNAL TEST EVALUATION")
    print("=" * 70)

    clean_records = evaluate_condition(
        loader=loader,
        models=models,
        device=device,
        corruption="clean",
        severity=0.0,
        seed=-1,
    )

    for model_name in models:

        model_df = pd.DataFrame([
            row for row in clean_records
            if row["model"] == model_name
        ])

        result = calculate_metrics(model_df)

        metric_row = {
            "model": model_name,
            "split": "external_test",
            "corruption": "clean",
            "severity": 0.0,
            "seed": -1,
            **result,
        }

        all_metrics.append(metric_row)

        print(f"\n{model_name}")
        print("Video AUC:", round(result["video_auc"], 6))
        print("Video AP:", round(result["video_ap"], 6))
        print("Video accuracy:", round(result["video_accuracy"], 6))
        print("Real recall:", round(result["real_recall"], 6))
        print("Fake recall:", round(result["fake_recall"], 6))

    all_predictions.extend(clean_records)

    save_results(
        all_predictions,
        all_metrics,
        output_dir,
    )

    # --------------------------------------------------
    # Multi-seed noisy evaluation
    # --------------------------------------------------

    condition_counter = 0

    for corruption, severity_levels in SEVERITY_LEVELS.items():

        for severity in severity_levels:

            for seed in CORRUPTION_SEEDS:

                condition_counter += 1

                print("\n" + "=" * 70)

                print(
                    f"NOISY CONDITION "
                    f"{condition_counter}/{total_conditions - 1}"
                )

                print("Corruption:", corruption)
                print("Severity:", severity)
                print("Seed:", seed)

                condition_records = evaluate_condition(
                    loader=loader,
                    models=models,
                    device=device,
                    corruption=corruption,
                    severity=severity,
                    seed=seed,
                )

                for model_name in models:

                    model_df = pd.DataFrame([
                        row for row in condition_records
                        if row["model"] == model_name
                    ])

                    result = calculate_metrics(model_df)

                    metric_row = {
                        "model": model_name,
                        "split": "external_test",
                        "corruption": corruption,
                        "severity": severity,
                        "seed": seed,
                        **result,
                    }

                    all_metrics.append(metric_row)

                    print(f"\n{model_name}")
                    print(
                        "Video AUC:",
                        round(result["video_auc"], 6),
                    )
                    print(
                        "Video AP:",
                        round(result["video_ap"], 6),
                    )
                    print(
                        "Video accuracy:",
                        round(result["video_accuracy"], 6),
                    )
                    print(
                        "Real recall:",
                        round(result["real_recall"], 6),
                    )
                    print(
                        "Fake recall:",
                        round(result["fake_recall"], 6),
                    )

                all_predictions.extend(condition_records)

                # Save after every completed seed/condition.
                predictions_path, metrics_path = save_results(
                    all_predictions,
                    all_metrics,
                    output_dir,
                )

                print("\nCurrent results saved.")
                print("Predictions:", predictions_path)
                print("Metrics:", metrics_path)

    # --------------------------------------------------
    # Five-seed summary
    # --------------------------------------------------

    metrics_df = pd.DataFrame(all_metrics)

    summary_df = create_seed_summary(metrics_df)

    summary_path = (
        output_dir / "celebdf_five_seed_noise_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    # --------------------------------------------------
    # Final output
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("CELEB-DF V2 ZERO-SHOT EVALUATION COMPLETED")
    print("=" * 70)

    print("Models evaluated:", len(models))
    print("Clean evaluations:", len(models))
    print(
        "Noisy condition/seed evaluations:",
        len(SEVERITY_LEVELS) * len(CORRUPTION_SEEDS),
    )

    print("\nOutput directory:", output_dir)
    print("Predictions:", output_dir / "celebdf_zero_shot_predictions.csv")
    print("Metrics:", output_dir / "celebdf_zero_shot_metrics.csv")
    print("Five-seed summary:", summary_path)


if __name__ == "__main__":
    main()
