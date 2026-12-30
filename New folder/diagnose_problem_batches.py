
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

TARGET_BATCHES = {7, 10, 11, 12}
BATCH_SIZE = 4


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

        if all(torch.is_tensor(v) for v in checkpoint.values()):
            return checkpoint

    raise RuntimeError(
        "Could not identify model state_dict in checkpoint."
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed_all(int(cfg.get("seed", 42)))

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nProblem Batch Diagnostic")
    print("=======================")
    print("Device:", device)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    dataset = FaceFrameDataset(
        root=cfg["data_root"],
        split="train",
        image_size=cfg["image_size"],
        train=True,
        paired_views=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=bool(cfg.get("pin_memory", False)),
        drop_last=False,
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

    state_dict = extract_state_dict(checkpoint)

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    print("Checkpoint loaded strictly.")
    print("Training samples:", len(dataset))
    print("Target batches:", sorted(TARGET_BATCHES))

    csv_path = OUTPUT_DIR / "problem_batch_samples.csv"

    records = []

    with torch.no_grad():
        for batch_index, batch in enumerate(loader, start=1):

            if batch_index not in TARGET_BATCHES:
                continue

            view1, view2, labels, paths = batch

            view1 = view1.to(device)
            view2 = view2.to(device)
            labels = labels.to(device)

            output1 = model(view1, return_aux=True)
            output2 = model(view2, return_aux=True)

            logits1 = output1["logits"]
            logits2 = output2["logits"]

            ce1 = F.cross_entropy(
                logits1,
                labels,
                reduction="none",
            )

            ce2 = F.cross_entropy(
                logits2,
                labels,
                reduction="none",
            )

            cam1 = F.cross_entropy(
                output1["cam_logits"],
                labels,
                reduction="none",
            )

            cam2 = F.cross_entropy(
                output2["cam_logits"],
                labels,
                reduction="none",
            )

            sphere1 = F.cross_entropy(
                output1["sphere_logits"],
                labels,
                reduction="none",
            )

            sphere2 = F.cross_entropy(
                output2["sphere_logits"],
                labels,
                reduction="none",
            )

            probs1 = torch.softmax(logits1, dim=1)
            probs2 = torch.softmax(logits2, dim=1)

            pred1 = probs1.argmax(dim=1)
            pred2 = probs2.argmax(dim=1)

            for i in range(len(labels)):
                label = int(labels[i].item())

                record = {
                    "batch": batch_index,
                    "sample_in_batch": i + 1,
                    "path": str(paths[i]),
                    "label": label,
                    "label_name": "fake" if label == 1 else "real",

                    "view1_prediction": int(pred1[i].item()),
                    "view1_fake_probability": float(
                        probs1[i, 1].item()
                    ),
                    "view1_classification_loss": float(
                        ce1[i].item()
                    ),
                    "view1_cam_loss": float(cam1[i].item()),
                    "view1_sphere_loss": float(
                        sphere1[i].item()
                    ),

                    "view2_prediction": int(pred2[i].item()),
                    "view2_fake_probability": float(
                        probs2[i, 1].item()
                    ),
                    "view2_classification_loss": float(
                        ce2[i].item()
                    ),
                    "view2_cam_loss": float(cam2[i].item()),
                    "view2_sphere_loss": float(
                        sphere2[i].item()
                    ),
                }

                records.append(record)

                print("\nBatch", batch_index,
                      "| Sample", i + 1)

                print("Path:", paths[i])
                print("True label:", record["label_name"])

                print(
                    "View 1: prediction =", record["view1_prediction"],
                    "| fake probability =",
                    f"{record['view1_fake_probability']:.6f}",
                )

                print(
                    "View 1 losses: CE =",
                    f"{record['view1_classification_loss']:.6f}",
                    "| CAM =",
                    f"{record['view1_cam_loss']:.6f}",
                    "| Sphere =",
                    f"{record['view1_sphere_loss']:.6f}",
                )

                print(
                    "View 2: prediction =", record["view2_prediction"],
                    "| fake probability =",
                    f"{record['view2_fake_probability']:.6f}",
                )

                print(
                    "View 2 losses: CE =",
                    f"{record['view2_classification_loss']:.6f}",
                    "| CAM =",
                    f"{record['view2_cam_loss']:.6f}",
                    "| Sphere =",
                    f"{record['view2_sphere_loss']:.6f}",
                )

    if not records:
        raise RuntimeError("No target batches were inspected.")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(records[0].keys()),
        )
        writer.writeheader()
        writer.writerows(records)

    print("\nDiagnostic completed.")
    print("Samples inspected:", len(records))
    print("CSV saved:", csv_path)


if __name__ == "__main__":
    main()
