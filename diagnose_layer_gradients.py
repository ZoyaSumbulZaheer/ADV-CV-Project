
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
    "real/original/046/frame_02.jpg",
    "real/original/046/frame_03.jpg",
    "real/original/046/frame_07.jpg",
}

GROUPS = [
    "stem",
    "layer1",
    "layer2",
    "layer3",
    "layer4",
    "align1",
    "align2",
    "align3",
    "align4",
    "fuse",
    "classifier",
    "cam_classifier",
    "cam_refinement",
    "vmf",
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

    raise RuntimeError("Could not identify model state_dict.")


def calculate_norm(gradients):
    total = 0.0

    for gradient in gradients:
        if gradient is not None:
            total += float(
                gradient.detach().float().pow(2).sum().item()
            )

    return total ** 0.5


def group_gradient_norms(named_parameters, gradients):
    grouped = {group: [] for group in GROUPS}

    for (name, parameter), gradient in zip(
        named_parameters, gradients
    ):
        if gradient is None:
            continue

        group = name.split(".", 1)[0]

        if group in grouped:
            grouped[group].append(gradient)

    return {
        group: calculate_norm(grouped[group])
        for group in GROUPS
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed_all(int(cfg.get("seed", 42)))

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nNetwork Layer Gradient Diagnostic")
    print("=================================")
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

    parameters = [
        parameter for _, parameter in named_parameters
    ]

    print("Checkpoint loaded strictly.")
    print("Trainable parameter tensors:", len(parameters))
    print("Target images:", len(TARGETS))

    records = []
    found = set()

    for index in range(len(dataset)):
        image, label, path = dataset[index]

        normalized_path = str(path).replace("\\", "/")

        matched = next(
            (
                target for target in TARGETS
                if normalized_path.endswith(target)
            ),
            None,
        )

        if matched is None:
            continue

        found.add(matched)

        image = image.unsqueeze(0).to(device)
        labels = torch.tensor(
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

        losses = {
            "classification": F.cross_entropy(
                output["logits"], labels
            ),
            "cam": F.cross_entropy(
                output["cam_logits"], labels
            ),
        }

        print("\n" + "=" * 70)
        print("IMAGE:", matched)
        print(
            "True label:",
            "REAL" if int(label) == 0 else "FAKE",
        )
        print(
            "Prediction:",
            "REAL" if prediction == 0 else "FAKE",
        )
        print(
            "Fake probability:",
            f"{probabilities[0, 1].item():.6f}",
        )

        for loss_name, loss in losses.items():

            gradients = torch.autograd.grad(
                loss,
                parameters,
                retain_graph=(loss_name == "classification"),
                create_graph=False,
                allow_unused=True,
            )

            norms = group_gradient_norms(
                named_parameters,
                gradients,
            )

            total_norm = calculate_norm(gradients)

            print(f"\n{loss_name.upper()} LOSS")
            print("Loss:", f"{loss.item():.6f}")
            print("Full-model gradient:", f"{total_norm:.6f}")

            record = {
                "image": matched,
                "branch": loss_name,
                "loss": float(loss.item()),
                "full_model_gradient_norm": total_norm,
            }

            for group, norm in norms.items():
                record[group] = norm
                print(f"  {group:18s}: {norm:.6f}")

            records.append(record)

    if found != TARGETS:
        missing = sorted(TARGETS - found)
        raise RuntimeError(
            f"Some target images were not found: {missing}"
        )

    csv_path = OUTPUT_DIR / "network_layer_gradient_results.csv"

    fieldnames = [
        "image",
        "branch",
        "loss",
        "full_model_gradient_norm",
    ] + GROUPS

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(records)

    print("\nVerification")
    print("============")
    print("Images inspected:", len(found))
    print("Branch measurements:", len(records))
    print("CSV:", csv_path.resolve())
    print("NETWORK LAYER DIAGNOSTIC PASSED")


if __name__ == "__main__":
    main()
