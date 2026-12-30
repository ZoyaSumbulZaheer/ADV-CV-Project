
import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from freqdebias.data import FaceFrameDataset
from freqdebias.model import FreqDebiasNet


CONFIG_PATH = Path("configs/freqdebias_700_v2_cpnacr.yaml")

CHECKPOINT_PATH = Path(
    "outputs_700_8frames_v2/corrected_v2/"
    "freqdebias/best.pt"
)

OUTPUT_DIR = Path(
    "outputs_700_8frames_v2_cpnacr/"
    "corrected_v2/video_activation_diagnostic"
)

STAGES = ["stem", "layer1", "layer2", "layer3", "layer4"]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value

        if all(torch.is_tensor(v) for v in checkpoint.values()):
            return checkpoint

    raise RuntimeError("Could not identify model state_dict.")


def activation_stats(tensor):
    tensor = tensor.detach().float()

    return {
        "mean": float(tensor.mean().item()),
        "std": float(tensor.std(unbiased=False).item()),
        "rms": float(tensor.square().mean().sqrt().item()),
        "zero_fraction": float(
            (tensor == 0).float().mean().item()
        ),
    }


def mean_or_nan(values):
    return float(np.mean(values)) if values else float("nan")


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed_all(int(cfg.get("seed", 42)))

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nFull Validation Video Activation Diagnostic")
    print("============================================")
    print("Device:", device)

    model = FreqDebiasNet(
        pretrained=False,
        vmf_dim=int(cfg["freqdebias"]["vmf_dim"]),
        imagenet_weights_path=None,
    ).to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        extract_state_dict(checkpoint),
        strict=True,
    )

    model.eval()

    print("Original FreqDebias checkpoint loaded strictly.")

    activations = {}

    def make_hook(name):
        def hook(module, inputs, output):
            activations[name] = output.detach()
        return hook

    handles = []

    for stage in STAGES:
        handles.append(
            getattr(model, stage).register_forward_hook(
                make_hook(stage)
            )
        )

    dataset = FaceFrameDataset(
        root=cfg["data_root"],
        split="val",
        image_size=int(cfg["image_size"]),
        train=False,
        paired_views=False,
    )

    print("Validation frames:", len(dataset))

    frame_records = []
    videos = defaultdict(list)

    try:
        for index in range(len(dataset)):

            image, label, path = dataset[index]
            label = int(label)

            image = image.unsqueeze(0).to(device)
            activations.clear()

            with torch.inference_mode():
                logits = model(image)

                probabilities = torch.softmax(
                    logits, dim=1
                )

                fake_probability = float(
                    probabilities[0, 1].item()
                )

                prediction = int(
                    probabilities.argmax(dim=1).item()
                )

            if len(activations) != len(STAGES):
                raise RuntimeError(
                    f"Missing activation at dataset index {index}"
                )

            path_obj = Path(str(path))
            video_key = str(path_obj.parent).replace("\\", "/")

            record = {
                "image": str(path),
                "video": video_key,
                "label": label,
                "prediction": prediction,
                "fake_probability": fake_probability,
                "frame_correct": int(prediction == label),
            }

            for stage in STAGES:
                stats = activation_stats(activations[stage])

                record[f"{stage}_rms"] = stats["rms"]
                record[f"{stage}_mean"] = stats["mean"]
                record[f"{stage}_std"] = stats["std"]
                record[f"{stage}_zero_fraction"] = (
                    stats["zero_fraction"]
                )

            frame_records.append(record)
            videos[video_key].append(record)

            if (index + 1) % 100 == 0:
                print(
                    f"Processed {index + 1}/{len(dataset)} frames"
                )

        # ------------------------------------------------
        # Aggregate frames into videos
        # ------------------------------------------------

        video_records = []

        for video_key, frames in sorted(videos.items()):

            labels = {frame["label"] for frame in frames}

            if len(labels) != 1:
                raise RuntimeError(
                    f"Inconsistent labels in video: {video_key}"
                )

            label = next(iter(labels))

            mean_fake_probability = mean_or_nan([
                frame["fake_probability"] for frame in frames
            ])

            video_prediction = int(
                mean_fake_probability >= 0.5
            )

            video_record = {
                "video": video_key,
                "label": label,
                "video_prediction": video_prediction,
                "video_correct": int(
                    video_prediction == label
                ),
                "frame_count": len(frames),
                "mean_fake_probability": mean_fake_probability,
                "frame_accuracy": mean_or_nan([
                    frame["frame_correct"] for frame in frames
                ]),
            }

            for stage in STAGES:
                for metric in (
                    "rms",
                    "mean",
                    "std",
                    "zero_fraction",
                ):
                    key = f"{stage}_{metric}"

                    video_record[key] = mean_or_nan([
                        frame[key] for frame in frames
                    ])

            video_records.append(video_record)

        # ------------------------------------------------
        # Save frame-level CSV
        # ------------------------------------------------

        frame_csv = (
            OUTPUT_DIR / "validation_frame_activations.csv"
        )

        frame_fields = list(frame_records[0].keys())

        with open(
            frame_csv,
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=frame_fields,
            )
            writer.writeheader()
            writer.writerows(frame_records)

        # ------------------------------------------------
        # Save video-level CSV
        # ------------------------------------------------

        video_csv = (
            OUTPUT_DIR / "validation_video_activations.csv"
        )

        video_fields = list(video_records[0].keys())

        with open(
            video_csv,
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=video_fields,
            )
            writer.writeheader()
            writer.writerows(video_records)

        # ------------------------------------------------
        # Summary by true class and video correctness
        # ------------------------------------------------

        groups = defaultdict(list)

        for record in video_records:
            key = (
                record["label"],
                record["video_correct"],
            )
            groups[key].append(record)

        summary_records = []

        for (label, correct), items in sorted(groups.items()):

            summary = {
                "true_class": (
                    "REAL" if label == 0 else "FAKE"
                ),
                "video_prediction_correct": correct,
                "video_count": len(items),
                "mean_fake_probability": mean_or_nan([
                    item["mean_fake_probability"]
                    for item in items
                ]),
            }

            for stage in STAGES:
                summary[f"{stage}_mean_rms"] = mean_or_nan([
                    item[f"{stage}_rms"]
                    for item in items
                ])

            summary_records.append(summary)

        summary_csv = (
            OUTPUT_DIR / "validation_video_activation_summary.csv"
        )

        summary_fields = list(summary_records[0].keys())

        with open(
            summary_csv,
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=summary_fields,
            )
            writer.writeheader()
            writer.writerows(summary_records)

        # ------------------------------------------------
        # Print compact report
        # ------------------------------------------------

        print("\nVIDEO-LEVEL RESULTS")
        print("===================")

        print("Total videos:", len(video_records))

        for label in (0, 1):
            subset = [
                item for item in video_records
                if item["label"] == label
            ]

            correct = sum(
                item["video_correct"] for item in subset
            )

            print(
                f"{'REAL' if label == 0 else 'FAKE'}: "
                f"{correct}/{len(subset)} correctly classified"
            )

        print("\nACTIVATION SUMMARY")
        print("==================")

        for item in summary_records:
            print(
                f"\n{item['true_class']} | "
                f"Video correct={item['video_prediction_correct']} | "
                f"Count={item['video_count']}"
            )

            for stage in STAGES:
                print(
                    f"  {stage:8s}: "
                    f"RMS={item[f'{stage}_mean_rms']:.6f}"
                )

        print("\nOUTPUT FILES")
        print("============")
        print(frame_csv.resolve())
        print(video_csv.resolve())
        print(summary_csv.resolve())

        print("\nFULL VIDEO DIAGNOSTIC PASSED")

    finally:
        for handle in handles:
            handle.remove()


if __name__ == "__main__":
    main()
