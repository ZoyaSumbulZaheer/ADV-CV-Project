
import argparse
from pathlib import Path

import pandas as pd
import torch
import yaml

from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    confusion_matrix,
)

from freqdebias.model import FreqDebiasNet
from freqdebias.data import FaceFrameDataset


def load_checkpoint(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if "model" not in checkpoint:
        raise KeyError(f"'model' state not found in {path}")

    return checkpoint


def build_model(cfg, device):
    model = FreqDebiasNet(
        pretrained=False,
        vmf_dim=cfg["freqdebias"]["vmf_dim"],
        imagenet_weights_path=None,
    )
    return model.to(device)


def replace_batchnorm_statistics(cp_state, freq_state):
    """
    Replace only BatchNorm running statistics and counters.
    All trainable CP-NACR parameters remain unchanged.
    """

    modified_state = {
        key: value.clone()
        for key, value in cp_state.items()
    }

    replaced = []

    for key in cp_state:

        is_bn_buffer = (
            key.endswith("running_mean")
            or key.endswith("running_var")
            or key.endswith("num_batches_tracked")
        )

        if is_bn_buffer and key in freq_state:

            if cp_state[key].shape != freq_state[key].shape:
                raise ValueError(
                    f"Shape mismatch for BatchNorm buffer: {key}"
                )

            modified_state[key] = freq_state[key].clone()
            replaced.append(key)

    return modified_state, replaced


def evaluate_model(model, loader, device, model_name):

    model.eval()
    records = []

    with torch.inference_mode():

        for images, labels, paths in loader:

            images = images.to(device)
            logits = model(images)

            probabilities = torch.softmax(
                logits, dim=1
            )[:, 1].cpu().tolist()

            for path, label, probability in zip(
                paths, labels.tolist(), probabilities
            ):

                records.append({
                    "model": model_name,
                    "path": str(path),
                    "label": int(label),
                    "fake_probability": float(probability),
                })

    return pd.DataFrame(records)


def calculate_metrics(df):

    y = df["label"].astype(int)
    p = df["fake_probability"].astype(float)

    frame_auc = roc_auc_score(y, p)
    frame_ap = average_precision_score(y, p)

    df = df.copy()

    df["video"] = df["path"].apply(
        lambda path: str(Path(path).parent)
    )

    video_df = df.groupby("video").agg(
        label=("label", "first"),
        fake_probability=("fake_probability", "mean"),
    ).reset_index()

    vy = video_df["label"].astype(int)
    vp = video_df["fake_probability"].astype(float)

    video_auc = roc_auc_score(vy, vp)
    video_ap = average_precision_score(vy, vp)

    video_pred = (vp >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        vy, video_pred, labels=[0, 1]
    ).ravel()

    return {
        "frames": len(df),
        "videos": len(video_df),
        "frame_auc": frame_auc,
        "frame_ap": frame_ap,
        "video_auc": video_auc,
        "video_ap": video_ap,
        "video_accuracy": accuracy_score(vy, video_pred),
        "real_recall": tn / max(tn + fp, 1),
        "fake_recall": tp / max(tp + fn, 1),
    }


def print_class_distribution(df, model_name):

    print(f"\n{model_name} probability distribution")

    for label, class_name in [(0, "REAL"), (1, "FAKE")]:

        values = df.loc[
            df["label"] == label, "fake_probability"
        ]

        print(f"\n{class_name}")
        print("Count:", len(values))
        print("Mean:", round(values.mean(), 6))
        print("Median:", round(values.median(), 6))
        print("Minimum:", round(values.min(), 6))
        print("Maximum:", round(values.max(), 6))
        print(
            "Predicted fake percentage:",
            round((values >= 0.5).mean() * 100, 2),
        )


def main():

    parser = argparse.ArgumentParser()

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
            "corrected_v2/bn_diagnostic"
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
    print("BATCH NORMALIZATION REPLACEMENT EXPERIMENT")
    print("=" * 65)
    print("Device:", device)

    # Load checkpoints on CPU.
    freq_checkpoint = load_checkpoint(args.freqdebias)
    cp_checkpoint = load_checkpoint(args.cpnacr)

    freq_state = freq_checkpoint["model"]
    cp_state = cp_checkpoint["model"]

    if set(freq_state.keys()) != set(cp_state.keys()):
        raise ValueError(
            "Checkpoint state keys differ. Cannot perform "
            "a controlled BatchNorm replacement."
        )

    # Construct a CP-NACR state with original FreqDebias BN buffers.
    cp_bn_state, replaced = replace_batchnorm_statistics(
        cp_state,
        freq_state,
    )

    print("\nBatchNorm replacement report")
    print("----------------------------")
    print("Buffers replaced:", len(replaced))

    if not replaced:
        raise RuntimeError("No BatchNorm buffers were replaced.")

    print("Running means:", sum(
        key.endswith("running_mean") for key in replaced
    ))

    print("Running variances:", sum(
        key.endswith("running_var") for key in replaced
    ))

    print("Batch counters:", sum(
        key.endswith("num_batches_tracked") for key in replaced
    ))

    # Load the validation dataset, not the test dataset.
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

    print("\nValidation dataset")
    print("------------------")
    print("Frames:", len(dataset))
    print("Batches:", len(loader))

    # Use one model instance sequentially to save GPU memory.
    model = build_model(cfg, device)

    states = [
        ("FreqDebias", freq_state),
        ("CP-NACR", cp_state),
        ("CP-NACR_BN_Replaced", cp_bn_state),
    ]

    all_predictions = []
    all_metrics = []

    for model_name, state in states:

        print("\n" + "=" * 65)
        print("Evaluating:", model_name)

        model.load_state_dict(state, strict=True)
        model.eval()

        predictions = evaluate_model(
            model,
            loader,
            device,
            model_name,
        )

        metrics = calculate_metrics(predictions)

        print_class_distribution(predictions, model_name)

        print("\nMetrics")
        for key, value in metrics.items():
            print(f"{key}: {value}")

        all_predictions.append(predictions)

        all_metrics.append({
            "model": model_name,
            **metrics,
        })

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = output_dir / "bn_replacement_predictions.csv"
    metrics_path = output_dir / "bn_replacement_metrics.csv"

    pd.concat(
        all_predictions,
        ignore_index=True,
    ).to_csv(predictions_path, index=False)

    pd.DataFrame(all_metrics).to_csv(
        metrics_path,
        index=False,
    )

    print("\n" + "=" * 65)
    print("BATCH NORMALIZATION EXPERIMENT COMPLETED")
    print("=" * 65)
    print("Predictions:", predictions_path)
    print("Metrics:", metrics_path)


if __name__ == "__main__":
    main()
