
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
    "corrected_v2/backbone_activation_diagnostic"
)

TARGETS = {
    "real/original/046/frame_02.jpg",
    "real/original/046/frame_03.jpg",
    "real/original/046/frame_07.jpg",
}

STAGES = [
    "stem",
    "layer1",
    "layer2",
    "layer3",
    "layer4",
]

MAX_SAMPLES_PER_CATEGORY = 10


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):

        for key in (
            "model_state_dict",
            "state_dict",
            "model",
        ):
            value = checkpoint.get(key)

            if isinstance(value, dict):
                return value

        if all(
            torch.is_tensor(value)
            for value in checkpoint.values()
        ):
            return checkpoint

    raise RuntimeError(
        "Could not identify model state_dict."
    )


def get_activation_stats(tensor):
    tensor = tensor.detach().float()

    return {
        "mean": tensor.mean().item(),
        "std": tensor.std(unbiased=False).item(),
        "minimum": tensor.min().item(),
        "maximum": tensor.max().item(),
        "zero_fraction": (
            tensor == 0
        ).float().mean().item(),
        "rms": tensor.square().mean().sqrt().item(),
    }


def normalize_path(path):
    return str(path).replace("\\", "/").lower()


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        CONFIG_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        cfg = yaml.safe_load(file)

    seed_all(int(cfg.get("seed", 42)))

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nBackbone Activation Diagnostic")
    print("================================")
    print("Device:", device)

    # --------------------------------------------------
    # Load the original FreqDebias checkpoint
    # --------------------------------------------------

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

    # --------------------------------------------------
    # Register hooks on the five backbone stages
    # --------------------------------------------------

    activations = {}

    def make_hook(stage_name):

        def hook(module, inputs, output):
            activations[stage_name] = (
                output.detach().float()
            )

        return hook

    handles = []

    for stage_name in STAGES:

        module = getattr(model, stage_name)

        handles.append(
            module.register_forward_hook(
                make_hook(stage_name)
            )
        )

    # --------------------------------------------------
    # Load deterministic datasets
    # --------------------------------------------------

    train_dataset = FaceFrameDataset(
        root=cfg["data_root"],
        split="train",
        image_size=int(cfg["image_size"]),
        train=False,
        paired_views=False,
    )

    val_dataset = FaceFrameDataset(
        root=cfg["data_root"],
        split="val",
        image_size=int(cfg["image_size"]),
        train=False,
        paired_views=False,
    )

    print("Training frames:", len(train_dataset))
    print("Validation frames:", len(val_dataset))

    records = []
    selected_counts = defaultdict(int)

    # --------------------------------------------------
    # Evaluate one image and record all stage activations
    # --------------------------------------------------

    def inspect_image(image, label, path, category):

        activations.clear()

        image = image.unsqueeze(0).to(device)

        with torch.inference_mode():

            logits = model(image)

            probabilities = torch.softmax(
                logits,
                dim=1,
            )

            prediction = int(
                probabilities.argmax(dim=1).item()
            )

            fake_probability = float(
                probabilities[0, 1].item()
            )

        if len(activations) != len(STAGES):
            raise RuntimeError(
                "Not all backbone hooks were activated."
            )

        image_name = str(path)

        print(
            f"\n{category}: {image_name}"
        )

        print(
            "True label:",
            "REAL" if label == 0 else "FAKE",
            "| Prediction:",
            "REAL" if prediction == 0 else "FAKE",
            "| Fake probability:",
            f"{fake_probability:.6f}",
        )

        for stage in STAGES:

            stats = get_activation_stats(
                activations[stage]
            )

            record = {
                "category": category,
                "image": image_name,
                "true_label": int(label),
                "prediction": prediction,
                "fake_probability": fake_probability,
                "stage": stage,
                **stats,
            }

            records.append(record)

            print(
                f"  {stage:8s} "
                f"mean={stats['mean']:.5f} "
                f"std={stats['std']:.5f} "
                f"RMS={stats['rms']:.5f} "
                f"zero={stats['zero_fraction']:.4f}"
            )

    try:

        # ==============================================
        # PART A: Inspect the three known problematic frames
        # ==============================================

        print("\nPART A: Problematic training frames")
        print("====================================")

        found_targets = set()

        for index in range(len(train_dataset)):

            image, label, path = train_dataset[index]

            normalized = normalize_path(path)

            matched = next(
                (
                    target
                    for target in TARGETS
                    if normalized.endswith(target)
                ),
                None,
            )

            if matched is None:
                continue

            found_targets.add(matched)

            inspect_image(
                image,
                int(label),
                path,
                "problematic_real",
            )

        if found_targets != TARGETS:

            missing = sorted(
                TARGETS - found_targets
            )

            raise RuntimeError(
                f"Problematic images not found: {missing}"
            )

        # ==============================================
        # PART B: Select comparison samples from validation
        # ==============================================

        print("\nPART B: Validation comparison samples")
        print("======================================")

        categories = {
            "correct_real": 0,
            "correct_fake": 0,
            "incorrect_real": 0,
            "incorrect_fake": 0,
        }

        for index in range(len(val_dataset)):

            image, label, path = val_dataset[index]

            image_batch = image.unsqueeze(0).to(device)

            with torch.inference_mode():

                logits = model(image_batch)

                prediction = int(
                    logits.argmax(dim=1).item()
                )

            label = int(label)

            if label == 0 and prediction == 0:
                category = "correct_real"

            elif label == 1 and prediction == 1:
                category = "correct_fake"

            elif label == 0 and prediction == 1:
                category = "incorrect_real"

            else:
                category = "incorrect_fake"

            if (
                categories[category]
                >= MAX_SAMPLES_PER_CATEGORY
            ):
                continue

            categories[category] += 1

            inspect_image(
                image,
                label,
                path,
                category,
            )

            if all(
                count >= MAX_SAMPLES_PER_CATEGORY
                for count in categories.values()
            ):
                break

        # ==============================================
        # PART C: Save image-level measurements
        # ==============================================

        image_csv = (
            OUTPUT_DIR /
            "backbone_activation_per_image.csv"
        )

        fieldnames = [
            "category",
            "image",
            "true_label",
            "prediction",
            "fake_probability",
            "stage",
            "mean",
            "std",
            "minimum",
            "maximum",
            "zero_fraction",
            "rms",
        ]

        with open(
            image_csv,
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )

            writer.writeheader()
            writer.writerows(records)

        # ==============================================
        # PART D: Save category-level summary
        # ==============================================

        grouped = defaultdict(list)

        for record in records:

            key = (
                record["category"],
                record["stage"],
            )

            grouped[key].append(record)

        summary_records = []

        summary_fields = [
            "category",
            "stage",
            "sample_count",
            "mean_activation",
            "mean_std",
            "mean_rms",
            "mean_zero_fraction",
            "mean_minimum",
            "mean_maximum",
        ]

        for (category, stage), items in sorted(
            grouped.items()
        ):

            summary_records.append({
                "category": category,
                "stage": stage,
                "sample_count": len(items),
                "mean_activation": float(
                    np.mean([
                        item["mean"]
                        for item in items
                    ])
                ),
                "mean_std": float(
                    np.mean([
                        item["std"]
                        for item in items
                    ])
                ),
                "mean_rms": float(
                    np.mean([
                        item["rms"]
                        for item in items
                    ])
                ),
                "mean_zero_fraction": float(
                    np.mean([
                        item["zero_fraction"]
                        for item in items
                    ])
                ),
                "mean_minimum": float(
                    np.mean([
                        item["minimum"]
                        for item in items
                    ])
                ),
                "mean_maximum": float(
                    np.mean([
                        item["maximum"]
                        for item in items
                    ])
                ),
            })

        summary_csv = (
            OUTPUT_DIR /
            "backbone_activation_summary.csv"
        )

        with open(
            summary_csv,
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=summary_fields,
            )

            writer.writeheader()
            writer.writerows(summary_records)

        # ==============================================
        # PART E: Final report
        # ==============================================

        print("\nFinal verification")
        print("==================")

        print("Problematic frames:", len(found_targets))

        for category, count in categories.items():
            print(f"{category}: {count}")

        print("Total activation records:", len(records))

        print(
            "Per-image CSV:",
            image_csv.resolve(),
        )

        print(
            "Summary CSV:",
            summary_csv.resolve(),
        )

        print("\nACTIVATION DIAGNOSTIC PASSED")

    finally:

        for handle in handles:
            handle.remove()


if __name__ == "__main__":
    main()
