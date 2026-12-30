
"""Evaluate Baseline, FreqDebias, NACR and CP-NACR under noise
on the same test set and identical corruption conditions.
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

    df = df.copy()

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


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Baseline, FreqDebias, NACR and CP-NACR "
            "under clean and noisy test conditions."
        )
    )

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
        "--nacr",
        default=(
            "outputs_700_8frames_v2_nacr/corrected_v2/"
            "nacr/best.pt"
        ),
    )

    parser.add_argument(
        "--cpnacr",
        default=(
            "outputs_700_8frames_v2_cpnacr/"
            "corrected_v2/cp_nacr/best.pt"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default=(
            "outputs_700_8frames_v2_cpnacr/"
            "corrected_v2/four_model_noise_test_evaluation"
        ),
    )

    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    device_name = cfg.get("device", "cpu")

    device = torch.device(
        device_name
        if device_name == "cpu" or torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 65)
    print("FOUR-MODEL NOISE ROBUSTNESS EVALUATION")
    print("=" * 65)

    print("Device:", device)

    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # --------------------------------------------------
    # Load independent test dataset
    # --------------------------------------------------

    dataset = FaceFrameDataset(
        cfg["data_root"],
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

    # --------------------------------------------------
    # Load all four models
    # --------------------------------------------------

    models = {
        "Baseline": load_model(
            args.baseline, cfg, device, "Baseline"
        ),

        "FreqDebias": load_model(
            args.freqdebias, cfg, device, "FreqDebias"
        ),

        "NACR": load_model(
            args.nacr, cfg, device, "NACR"
        ),

        "CP-NACR": load_model(
            args.cpnacr, cfg, device, "CP-NACR"
        ),
    }

    # --------------------------------------------------
    # Define corruption conditions
    # --------------------------------------------------

    conditions = [("clean", 0.0)]

    for corruption, levels in SEVERITY_LEVELS.items():

        for severity in levels:
            conditions.append((corruption, severity))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = (
        output_dir / "noise_test_predictions.csv"
    )

    metrics_path = (
        output_dir / "noise_test_metrics.csv"
    )

    all_predictions = []
    all_metrics = []

    print("\nEvaluation information")
    print("----------------------")
    print("Models:", list(models.keys()))
    print("Number of conditions:", len(conditions))
    print("Output directory:", output_dir)

    # --------------------------------------------------
    # Evaluate every condition
    # --------------------------------------------------

    for condition_index, (corruption, severity) in enumerate(
        conditions, start=1
    ):

        print("\n" + "=" * 65)

        print(
            f"Condition {condition_index}/{len(conditions)}: "
            f"{corruption}, severity={severity}"
        )

        condition_records = []

        for batch_index, (images, labels, paths) in enumerate(loader):

            images = images.to(device)
            labels_list = labels.tolist()

            # Generate the corrupted batch once.
            # Every model receives exactly the same images.

            if corruption == "clean":

                evaluation_images = images

            else:

                evaluation_images = apply_corruption(
                    images,
                    corruption=corruption,
                    severity=severity,
                    seed=20261220 + batch_index,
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
                            "model": model_name,
                            "split": "test",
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

        # --------------------------------------------------
        # Calculate metrics separately for each model
        # --------------------------------------------------

        for model_name in models:

            model_df = condition_df[
                condition_df["model"] == model_name
            ].copy()

            metrics = calculate_metrics(model_df)

            row = {
                "model": model_name,
                "split": "test",
                "corruption": corruption,
                "severity": severity,
                **metrics,
            }

            all_metrics.append(row)

            print("\n", model_name)

            print(
                "Frame AUC:",
                round(metrics["frame_auc"], 6),
            )

            print(
                "Video AUC:",
                round(metrics["video_auc"], 6),
            )

            print(
                "Video AP:",
                round(metrics["video_ap"], 6),
            )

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

        # Save after every completed condition.
        pd.DataFrame(all_predictions).to_csv(
            predictions_path,
            index=False,
        )

        pd.DataFrame(all_metrics).to_csv(
            metrics_path,
            index=False,
        )

        print("\nCondition saved successfully.")

    # --------------------------------------------------
    # Final summary
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("FOUR-MODEL NOISE EVALUATION COMPLETED")
    print("=" * 65)

    print("Models evaluated:", len(models))
    print("Conditions evaluated:", len(conditions))

    print("Results directory:", output_dir)

    print("Predictions:", predictions_path)
    print("Metrics:", metrics_path)


if __name__ == "__main__":
    main()
