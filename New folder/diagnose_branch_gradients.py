
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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
    "corrected_v2/problem_batch_diagnostic"
)

TARGETS = {
    "real/original/036/frame_00.jpg",
    "real/original/036/frame_01.jpg",
    "real/original/036/frame_02.jpg",
    "real/original/036/frame_03.jpg",
    "real/original/038/frame_04.jpg",
    "real/original/038/frame_05.jpg",
    "real/original/038/frame_06.jpg",
    "real/original/038/frame_07.jpg",
    "real/original/046/frame_00.jpg",
    "real/original/046/frame_01.jpg",
    "real/original/046/frame_02.jpg",
    "real/original/046/frame_03.jpg",
    "real/original/046/frame_04.jpg",
    "real/original/046/frame_05.jpg",
    "real/original/046/frame_06.jpg",
    "real/original/046/frame_07.jpg",
}

BRANCHES = [
    ("classification", "logits", "classifier"),
    ("cam", "cam_logits", "cam_classifier"),
    ("sphere", "sphere_logits", "vmf"),
]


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

    raise RuntimeError(
        "Could not identify model state_dict in checkpoint."
    )


def gradient_norm(gradients):
    squared_sum = 0.0

    for gradient in gradients:
        if gradient is not None:
            squared_sum += float(
                gradient.detach().float().pow(2).sum().item()
            )

    return squared_sum ** 0.5


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed_all(int(cfg.get("seed", 42)))

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nPer-Branch Gradient Diagnostic")
    print("==============================")
    print("Device:", device)

    dataset = FaceFrameDataset(
        root=cfg["data_root"],
        split="train",
        image_size=int(cfg["image_size"]),
        train=False,
        paired_views=False,
    )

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

    named_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]

    parameter_names = [item[0] for item in named_parameters]
    parameters = [item[1] for item in named_parameters]

    print("Checkpoint loaded strictly.")
    print("Training dataset samples:", len(dataset))
    print("Trainable parameter tensors:", len(parameters))
    print("Target images:", len(TARGETS))

    records = []
    found = set()

    for index in range(len(dataset)):
        image, label, path = dataset[index]

        normalized_path = str(path).replace("\\", "/")

        matched_target = next(
            (
                target
                for target in TARGETS
                if normalized_path.endswith(target)
            ),
            None,
        )

        if matched_target is None:
            continue

        found.add(matched_target)

        image = image.unsqueeze(0).to(device)
        label_tensor = torch.tensor(
            [int(label)],
            dtype=torch.long,
            device=device,
        )

        output = model(image, return_aux=True)

        probabilities = torch.softmax(
            output["logits"], dim=1
        )

        prediction = int(
            probabilities.argmax(dim=1).item()
        )

        fake_probability = float(
            probabilities[0, 1].item()
        )

        record = {
            "path": matched_target,
            "label": int(label),
            "prediction": prediction,
            "fake_probability": fake_probability,
        }

        print("\n" + "=" * 65)
        print("Image:", matched_target)
        print(
            "True label:",
            "REAL" if int(label) == 0 else "FAKE",
        )
        print(
            "Prediction:",
            "REAL" if prediction == 0 else "FAKE",
        )
        print("Fake probability:", f"{fake_probability:.6f}")

        for branch_index, (
            branch_name,
            output_key,
            head_prefix,
        ) in enumerate(BRANCHES):

            branch_logits = output[output_key]

            branch_loss = F.cross_entropy(
                branch_logits,
                label_tensor,
            )

            gradients = torch.autograd.grad(
                branch_loss,
                parameters,
                retain_graph=(
                    branch_index < len(BRANCHES) - 1
                ),
                create_graph=False,
                allow_unused=True,
            )

            total_norm = gradient_norm(gradients)

            head_gradients = [
                gradient
                for name, gradient in zip(
                    parameter_names, gradients
                )
                if name.startswith(head_prefix + ".")
            ]

            head_norm = gradient_norm(head_gradients)

            record[f"{branch_name}_loss"] = float(
                branch_loss.detach().item()
            )

            record[f"{branch_name}_total_gradient_norm"] = (
                total_norm
            )

            record[f"{branch_name}_head_gradient_norm"] = (
                head_norm
            )

            print(f"\n{branch_name.upper()} BRANCH")
            print(
                "Loss:",
                f"{record[f'{branch_name}_loss']:.6f}",
            )
            print(
                "Full-model gradient norm:",
                f"{total_norm:.6f}",
            )
            print(
                "Branch-head gradient norm:",
                f"{head_norm:.6f}",
            )

        records.append(record)

    csv_path = OUTPUT_DIR / "per_branch_gradient_results.csv"

    if records:
        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(records[0].keys()),
            )
            writer.writeheader()
            writer.writerows(records)

    print("\nFinal verification")
    print("==================")
    print("Images inspected:", len(records))
    print("Missing images:", len(TARGETS - found))
    print("CSV:", csv_path.resolve())

    if found != TARGETS:
        print("Missing targets:", sorted(TARGETS - found))
        raise RuntimeError(
            "Some target images were not inspected."
        )

    print("PER-BRANCH GRADIENT DIAGNOSTIC PASSED")


if __name__ == "__main__":
    main()
