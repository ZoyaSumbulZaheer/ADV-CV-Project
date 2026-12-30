
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from torch.utils.data import DataLoader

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


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed_all(int(cfg.get("seed", 42)))

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nDeterministic Problem Frame Diagnostic")
    print("======================================")
    print("Device:", device)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    # train=False disables training augmentation.
    dataset = FaceFrameDataset(
        root=cfg["data_root"],
        split="train",
        image_size=cfg["image_size"],
        train=False,
        paired_views=False,
    )

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        pin_memory=bool(cfg.get("pin_memory", False)),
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

    print("Checkpoint loaded strictly.")
    print("Dataset samples:", len(dataset))
    print("Target images:", len(TARGETS))

    records = []
    found = set()

    with torch.no_grad():
        for images, labels, paths in loader:

            normalized_paths = [
                str(p).replace("\\", "/")
                for p in paths
            ]

            selected = [
                i for i, path in enumerate(normalized_paths)
                if any(path.endswith(target) for target in TARGETS)
            ]

            if not selected:
                continue

            images = images[selected].to(device)
            labels = labels[selected].to(device)

            selected_paths = [
                normalized_paths[i] for i in selected
            ]

            output = model(images, return_aux=True)

            logits = output["logits"]
            cam_logits = output["cam_logits"]
            sphere_logits = output["sphere_logits"]

            probabilities = torch.softmax(logits, dim=1)
            predictions = probabilities.argmax(dim=1)

            classification_losses = F.cross_entropy(
                logits, labels, reduction="none"
            )

            cam_losses = F.cross_entropy(
                cam_logits, labels, reduction="none"
            )

            sphere_losses = F.cross_entropy(
                sphere_logits, labels, reduction="none"
            )

            for i, path in enumerate(selected_paths):

                label = int(labels[i].item())
                prediction = int(predictions[i].item())

                suffix = next(
                    target for target in TARGETS
                    if path.endswith(target)
                )
                found.add(suffix)

                record = {
                    "path": path,
                    "label": label,
                    "prediction": prediction,
                    "fake_probability": float(
                        probabilities[i, 1].item()
                    ),
                    "real_logit": float(logits[i, 0].item()),
                    "fake_logit": float(logits[i, 1].item()),
                    "classification_loss": float(
                        classification_losses[i].item()
                    ),
                    "cam_loss": float(cam_losses[i].item()),
                    "sphere_loss": float(sphere_losses[i].item()),
                    "sphere_real_logit": float(
                        sphere_logits[i, 0].item()
                    ),
                    "sphere_fake_logit": float(
                        sphere_logits[i, 1].item()
                    ),
                }

                records.append(record)

                print("\nImage:", suffix)
                print("True label:", "REAL" if label == 0 else "FAKE")
                print(
                    "Prediction:",
                    "REAL" if prediction == 0 else "FAKE",
                )
                print(
                    "Fake probability:",
                    f"{record['fake_probability']:.6f}",
                )
                print(
                    "Classification loss:",
                    f"{record['classification_loss']:.6f}",
                )
                print(
                    "CAM loss:",
                    f"{record['cam_loss']:.6f}",
                )
                print(
                    "Sphere loss:",
                    f"{record['sphere_loss']:.6f}",
                )
                print(
                    "Classification logits:",
                    record["real_logit"],
                    record["fake_logit"],
                )
                print(
                    "Sphere logits:",
                    record["sphere_real_logit"],
                    record["sphere_fake_logit"],
                )

    csv_path = OUTPUT_DIR / "deterministic_problem_frames.csv"

    if records:
        with open(
            csv_path, "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=list(records[0].keys())
            )
            writer.writeheader()
            writer.writerows(records)

    print("\nVerification")
    print("============")
    print("Found images:", len(found))
    print("Missing images:", len(TARGETS - found))
    print("CSV:", csv_path.resolve())

    if found != TARGETS:
        print("WARNING: Some target images were not found.")
        print("Missing:", sorted(TARGETS - found))
    else:
        print("All 16 target images inspected successfully.")


if __name__ == "__main__":
    main()
