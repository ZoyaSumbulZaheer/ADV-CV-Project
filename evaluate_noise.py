
"""Evaluate baseline and FreqDebias under clean and noisy conditions."""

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
    confusion_matrix,
)

from freqdebias.model import FreqDebiasNet
from freqdebias.data import FaceFrameDataset
from freqdebias.corruptions import apply_corruption, SEVERITY_LEVELS


def load_model(checkpoint_path, cfg, device, model_name):
    """Load an existing checkpoint without training."""

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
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

    state_dict = checkpoint["model"]

    # The older baseline checkpoint may not contain the two
    # subsequently added CAM refinement parameters.
    incompatible = model.load_state_dict(
        state_dict,
        strict=False,
    )

    allowed_missing = {
        "cam_refinement.gamma",
        "cam_refinement.beta",
    }

    missing = set(incompatible.missing_keys)
    unexpected = set(incompatible.unexpected_keys)

    if unexpected:
        raise RuntimeError(
            f"{model_name}: unexpected checkpoint keys: "
            f"{sorted(unexpected)}"
        )

    if missing - allowed_missing:
        raise RuntimeError(
            f"{model_name}: unexpected missing model keys: "
            f"{sorted(missing)}"
        )

    # if model_name == "FreqDebias" and missing:
    #     raise RuntimeError(
    #         "FreqDebias checkpoint is missing parameters: "
    #         f"{sorted(missing)}"
    #     )

    model.to(device)
    model.eval()

    print(f"\nLoaded {model_name}")
    print("Checkpoint:", checkpoint_path)
    print("Checkpoint epoch:", checkpoint.get("epoch", "unknown"))
    print("Missing keys:", sorted(missing))

    return model


def evaluate_one_condition(
    models,
    loader,
    device,
    corruption,
    severity,
):
    """Evaluate both models using the same input corruption."""

    records = []

    for batch_index, batch in enumerate(loader):

        images, labels, paths = batch

        images = images.to(device)
        labels = labels.to(device)

        if corruption == "clean":
            evaluation_images = images
        else:
            evaluation_images = apply_corruption(
                images,
                corruption=corruption,
                severity=severity,
                seed=20261220 + batch_index,
            )

        # Both models receive exactly the same corrupted batch.
        with torch.no_grad():

            for model_name, model in models.items():

                logits = model(evaluation_images)
                probabilities = torch.softmax(logits, dim=1)[:, 1]

                probabilities = probabilities.detach().cpu().tolist()
                batch_labels = labels.detach().cpu().tolist()

                for path, label, probability in zip(
                    paths,
                    batch_labels,
                    probabilities,
                ):
                    records.append({
                        "model": model_name,
                        "corruption": corruption,
                        "severity": severity,
                        "path": str(path),
                        "label": int(label),
                        "fake_probability": float(probability),
                    })

    return records


def calculate_metrics(predictions):
    """Calculate frame-level and video-level metrics."""

    df = predictions.copy()

    # Frame-level metrics.
    y = df["label"].astype(int)
    p = df["fake_probability"].astype(float)

    frame_auc = roc_auc_score(y, p)
    frame_ap = average_precision_score(y, p)
    frame_accuracy = accuracy_score(y, p >= 0.5)

    # A video is identified by its parent directory.
    df["video"] = (
        df["path"]
        .str.replace("/", "\\", regex=False)
        .str.rsplit("\\", n=1)
        .str[0]
    )

    video_df = df.groupby("video").agg(
        label=("label", "first"),
        fake_probability=("fake_probability", "mean"),
    ).reset_index()

    # Confirm each video has a consistent label.
    label_counts = df.groupby("video")["label"].nunique()

    if (label_counts > 1).any():
        raise ValueError("A video has inconsistent frame labels.")

    vy = video_df["label"].astype(int)
    vp = video_df["fake_probability"].astype(float)

    video_auc = roc_auc_score(vy, vp)
    video_ap = average_precision_score(vy, vp)
    video_accuracy = accuracy_score(vy, vp >= 0.5)

    tn, fp, fn, tp = confusion_matrix(
        vy,
        vp >= 0.5,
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
        "video_auc": video_auc,
        "video_ap": video_ap,
        "video_accuracy": video_accuracy,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "real_recall": real_recall,
        "fake_recall": fake_recall,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/freqdebias_700.yaml",
    )

    parser.add_argument(
        "--baseline",
        default="outputs_700_8frames/baseline/best.pt",
    )

    parser.add_argument(
        "--freqdebias",
        default="outputs_700_8frames/freqdebias/best.pt",
    )

    parser.add_argument(
        "--output-dir",
        default="outputs_700_8frames/noise_robustness",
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

    # Load validation dataset.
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

    print("Validation frames:", len(dataset))
    print("Validation batches:", len(loader))

    # Load both trained models.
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

    # Clean condition plus all nine noise conditions.
    conditions = [("clean", 0.0)]

    for corruption, levels in SEVERITY_LEVELS.items():
        for severity in levels:
            conditions.append((corruption, severity))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_predictions = []
    all_metrics = []

    print("\nStarting noise robustness evaluation.")
    print("Number of conditions:", len(conditions))

    for condition_index, (corruption, severity) in enumerate(
        conditions, start=1
    ):

        print("\n" + "=" * 65)
        print(
            f"Condition {condition_index}/{len(conditions)}: "
            f"{corruption}, severity={severity}"
        )

        records = evaluate_one_condition(
            models=models,
            loader=loader,
            device=device,
            corruption=corruption,
            severity=severity,
        )

        condition_df = pd.DataFrame(records)

        for model_name in models:

            model_df = condition_df[
                condition_df["model"] == model_name
            ].copy()

            metrics = calculate_metrics(model_df)

            row = {
                "model": model_name,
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

        all_predictions.extend(records)

        # Save after every condition so completed results are retained.
        pd.DataFrame(all_predictions).to_csv(
            output_dir / "noise_predictions.csv",
            index=False,
        )

        pd.DataFrame(all_metrics).to_csv(
            output_dir / "noise_metrics.csv",
            index=False,
        )

    print("\n" + "=" * 65)
    print("NOISE EVALUATION COMPLETED")

    print("Predictions saved to:")
    print(output_dir / "noise_predictions.csv")

    print("Metrics saved to:")
    print(output_dir / "noise_metrics.csv")


if __name__ == "__main__":
    main()
