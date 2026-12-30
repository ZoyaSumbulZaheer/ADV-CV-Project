
"""
Five-seed validation noise evaluation.

Compares:
1. Original FreqDebias
2. Frozen-BN CP-NACR

Uses:
- Validation split only
- Identical corrupted images for both models
- Five independent corruption seeds
- Mean of eight frame probabilities for video-level evaluation

Does not access or modify the test split or model checkpoints.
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
    print(
        "Best validation objective:",
        checkpoint.get("best_val_loss", "unknown"),
    )
    print("Model tensors:", len(checkpoint["model"]))
    print("Strict loading: passed")

    return model


def calculate_metrics(df):

    if df.empty:
        raise ValueError("No predictions available.")

    df = df.copy()

    y = df["label"].astype(int)
    p = df["fake_probability"].astype(float)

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

    # Aggregate eight frame predictions into one video.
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
        frame_count=("path", "nunique"),
    ).reset_index()

    if not (video_df["frame_count"] == 8).all():
        raise ValueError(
            "Expected exactly 8 unique frames per validation video."
        )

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
        vy, video_pred, labels=[0, 1]
    ).ravel()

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

        "real_recall": tn / max(tn + fp, 1),
        "fake_recall": tp / max(tp + fn, 1),
    }


def evaluate_one_seed(
    seed,
    models,
    loader,
    conditions,
    output_root,
):

    print("\n" + "#" * 70)
    print(f"STARTING CORRUPTION SEED: {seed}")
    print("#" * 70)

    seed_dir = output_root / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = (
        seed_dir / "validation_noise_predictions.csv"
    )

    metrics_path = (
        seed_dir / "validation_noise_metrics.csv"
    )

    all_predictions = []
    all_metrics = []

    for condition_index, (corruption, severity) in enumerate(
        conditions, start=1
    ):

        print("\n" + "=" * 65)

        print(
            f"Seed {seed} | "
            f"Condition {condition_index}/{len(conditions)}: "
            f"{corruption}, severity={severity}"
        )

        condition_records = []

        for batch_index, (images, labels, paths) in enumerate(loader):

            images = images.to(next(iter(models.values())).device if False else images.device)

            images = images.to(
                next(iter(models.values())).classifier.weight.device
            )

            labels_list = labels.tolist()

            # Generate corruption only once.
            # Both models receive exactly the same images.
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
                        paths, labels_list, probabilities
                    ):

                        condition_records.append({
                            "seed": seed,
                            "model": model_name,
                            "split": "val",
                            "corruption": corruption,
                            "severity": severity,
                            "path": str(path),
                            "label": int(label),
                            "fake_probability": float(probability),
                        })

            if (batch_index + 1) % 50 == 0:
                print(
                    f"Processed batches: "
                    f"{batch_index + 1}/{len(loader)}"
                )

        condition_df = pd.DataFrame(condition_records)

        for model_name in models:

            model_df = condition_df[
                condition_df["model"] == model_name
            ].copy()

            metrics = calculate_metrics(model_df)

            row = {
                "seed": seed,
                "model": model_name,
                "split": "val",
                "corruption": corruption,
                "severity": severity,
                **metrics,
            }

            all_metrics.append(row)

            print("\n", model_name)
            print("Frame AUC:", round(metrics["frame_auc"], 6))
            print("Video AUC:", round(metrics["video_auc"], 6))
            print("Video AP:", round(metrics["video_ap"], 6))
            print(
                "Video accuracy:",
                round(metrics["video_accuracy"], 6),
            )
            print(
                "Real recall:",
                round(metrics["real_recall"], 6),
            )
            print(
                "Fake recall:",
                round(metrics["fake_recall"], 6),
            )

        all_predictions.extend(condition_records)

        # Save progress after each condition.
        pd.DataFrame(all_predictions).to_csv(
            predictions_path,
            index=False,
        )

        pd.DataFrame(all_metrics).to_csv(
            metrics_path,
            index=False,
        )

        print("Condition saved successfully.")

    print("\nSeed evaluation completed:", seed)

    return (
        pd.DataFrame(all_predictions),
        pd.DataFrame(all_metrics),
    )


def main():

    parser = argparse.ArgumentParser(
        description="Five-seed Frozen-BN CP-NACR validation evaluation."
    )

    parser.add_argument(
        "--config",
        default="configs/freqdebias_700_v2.yaml",
    )

    parser.add_argument(
        "--freqdebias",
        default=(
            "outputs_700_8frames_v2/corrected_v2/"
            "freqdebias/best.pt"
        ),
    )

    parser.add_argument(
        "--frozen-bn",
        dest="frozen_bn",
        default=(
            "outputs_700_8frames_v2_cpnacr/"
            "frozen_bn_v1/cp_nacr/best.pt"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default=(
            "outputs_700_8frames_v2_cpnacr/"
            "frozen_bn_v1/validation_noise_multiseed"
        ),
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[
            20261220,
            20261221,
            20261222,
            20261223,
            20261224,
        ],
    )

    args = parser.parse_args()

    if len(args.seeds) != len(set(args.seeds)):
        raise ValueError("Duplicate seeds are not allowed.")

    with open(args.config, "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    device_name = cfg.get("device", "cpu")

    device = torch.device(
        device_name
        if device_name == "cpu" or torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 70)
    print("FIVE-SEED VALIDATION NOISE EVALUATION")
    print("=" * 70)

    print("Device:", device)
    print("Split: validation only")
    print("Seeds:", args.seeds)
    print("Test split will NOT be loaded.")

    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # Load validation dataset only.
    dataset = FaceFrameDataset(
        cfg["data_root"],
        split="val",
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

    print("\nValidation frames:", len(dataset))
    print("Validation batches:", len(loader))

    # Load checkpoints only once.
    models = {
        "FreqDebias": load_model(
            args.freqdebias,
            cfg,
            device,
            "Original FreqDebias",
        ),

        "Frozen-BN CP-NACR": load_model(
            args.frozen_bn,
            cfg,
            device,
            "Frozen-BN CP-NACR",
        ),
    }

    conditions = [("clean", 0.0)]

    for corruption, levels in SEVERITY_LEVELS.items():
        for severity in levels:
            conditions.append((corruption, severity))

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    print("\nConditions per seed:", len(conditions))
    print("Output directory:", output_root)

    combined_predictions = []
    combined_metrics = []

    # Evaluate every seed separately.
    for seed in args.seeds:

        seed_predictions, seed_metrics = evaluate_one_seed(
            seed=seed,
            models=models,
            loader=loader,
            conditions=conditions,
            output_root=output_root,
        )

        combined_predictions.append(seed_predictions)
        combined_metrics.append(seed_metrics)

        # Save combined progress after each completed seed.
        pd.concat(
            combined_predictions,
            ignore_index=True,
        ).to_csv(
            output_root / "all_seeds_predictions.csv",
            index=False,
        )

        pd.concat(
            combined_metrics,
            ignore_index=True,
        ).to_csv(
            output_root / "all_seeds_metrics.csv",
            index=False,
        )

        print("\nCombined results updated.")

    # --------------------------------------------------
    # Summary across seeds
    # --------------------------------------------------

    metrics_df = pd.concat(
        combined_metrics,
        ignore_index=True,
    )

    noisy_df = metrics_df[
        metrics_df["corruption"] != "clean"
    ].copy()

    # Average the nine noisy conditions within each seed/model.
    seed_noisy = (
        noisy_df.groupby(["seed", "model"])["video_auc"]
        .mean()
        .reset_index(name="mean_noisy_video_auc")
    )

    # Calculate mean and standard deviation across seeds.
    noisy_summary = (
        seed_noisy.groupby("model")["mean_noisy_video_auc"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )

    clean_df = metrics_df[
        metrics_df["corruption"] == "clean"
    ].copy()

    clean_summary = (
        clean_df.groupby("model")["video_auc"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )

    print("\n" + "=" * 70)
    print("FIVE-SEED FINAL SUMMARY")
    print("=" * 70)

    print("\nClean video AUC across seeds:")
    print(clean_summary.to_string(index=False))

    print("\nMean noisy video AUC across seeds:")
    print(noisy_summary.to_string(index=False))

    # Per-condition seed averages.
    condition_summary = (
        metrics_df.groupby(
            ["model", "corruption", "severity"]
        )["video_auc"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )

    condition_summary.to_csv(
        output_root / "five_seed_condition_summary.csv",
        index=False,
    )

    clean_summary.to_csv(
        output_root / "five_seed_clean_summary.csv",
        index=False,
    )

    noisy_summary.to_csv(
        output_root / "five_seed_mean_noisy_summary.csv",
        index=False,
    )

    print("\nSaved output files:")
    print("1. all_seeds_predictions.csv")
    print("2. all_seeds_metrics.csv")
    print("3. five_seed_condition_summary.csv")
    print("4. five_seed_clean_summary.csv")
    print("5. five_seed_mean_noisy_summary.csv")

    print("\nFIVE-SEED EVALUATION COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
