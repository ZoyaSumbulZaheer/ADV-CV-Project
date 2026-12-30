# import argparse, yaml, torch
# import numpy as np
# from torch.utils.data import DataLoader
# from freqdebias.data import FaceFrameDataset
# from freqdebias.model import FreqDebiasNet
# from freqdebias.metrics import compute_metrics

# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--config", default="configs/default.yaml")
#     ap.add_argument("--checkpoint", required=True)
#     ap.add_argument("--split", default="test")
#     ap.add_argument("--data-root", default=None)
#     args = ap.parse_args()
#     cfg = yaml.safe_load(open(args.config))
#     root = args.data_root or cfg["data_root"]
#     device = torch.device(cfg["device"] if cfg["device"] == "cpu" or torch.cuda.is_available() else "cpu")
#     ds = FaceFrameDataset(root, args.split, cfg["image_size"], train=False)
#     loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False,
#                         num_workers=cfg["num_workers"])
#     model = FreqDebiasNet(pretrained=False, vmf_dim=cfg["freqdebias"]["vmf_dim"]).to(device)
#     ckpt = torch.load(args.checkpoint, map_location=device)
#     # model.load_state_dict(ckpt["model"], strict=False)
#     model.load_state_dict(ckpt["model"], strict=True)
#     model.eval()
#     labels, scores, paths = [], [], []
#     with torch.no_grad():
#         for x, y, p in loader:
#             logits = model(x.to(device))
#             prob = torch.softmax(logits, dim=1)[:, 1]
#             labels.extend(y.numpy().tolist())
#             scores.extend(prob.cpu().numpy().tolist())
#             paths.extend(p)
#     result = compute_metrics(labels, scores)
#     print("Frame-level metrics:")
#     print(result)
#     with open("evaluation_predictions.csv", "w") as f:
#         f.write("path,label,fake_probability\\n")
#         for p, y, s in zip(paths, labels, scores):
#             f.write(f'"{p}",{y},{s:.8f}\\n')

# if __name__ == "__main__":
#     main()

import argparse
import csv
from pathlib import Path

import yaml
import torch

from torch.utils.data import DataLoader

from freqdebias.data import FaceFrameDataset
from freqdebias.model import FreqDebiasNet
from freqdebias.metrics import compute_metrics


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--config",
        default="configs/default.yaml"
    )

    ap.add_argument(
        "--checkpoint",
        required=True
    )

    ap.add_argument(
        "--split",
        default="val",
        choices=["train", "val"]
    )

    ap.add_argument(
        "--data-root",
        default=None
    )

    ap.add_argument(
        "--predictions-output",
        default=None
    )

    args = ap.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    root = args.data_root or cfg["data_root"]

    device = torch.device(
        cfg["device"]
        if cfg["device"] == "cpu" or torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)
    print("Dataset root:", root)
    print("Evaluation split:", args.split)

    ds = FaceFrameDataset(
        root,
        args.split,
        cfg["image_size"],
        train=False
    )

    loader = DataLoader(
        ds,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"]
    )

    model = FreqDebiasNet(
        pretrained=False,
        vmf_dim=cfg["freqdebias"]["vmf_dim"]
    ).to(device)

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model"],
        strict=True
    )

    model.eval()

    labels = []
    scores = []
    paths = []

    with torch.no_grad():

        for x, y, p in loader:

            x = x.to(device)

            logits = model(x)

            probabilities = torch.softmax(
                logits,
                dim=1
            )[:, 1]

            labels.extend(y.numpy().tolist())

            scores.extend(
                probabilities.cpu().numpy().tolist()
            )

            paths.extend(p)

    result = compute_metrics(
        labels,
        scores
    )

    print("\n========== EVALUATION RESULTS ==========")

    print("Checkpoint:", args.checkpoint)
    print("Number of frames:", len(labels))

    print("\nFrame-level metrics:")
    print(result)

    if args.predictions_output:

        output_path = Path(args.predictions_output)

    else:

        checkpoint_dir = Path(args.checkpoint).parent

        output_path = (
            checkpoint_dir /
            f"predictions_{args.split}.csv"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "path",
            "label",
            "fake_probability"
        ])

        for p, y, s in zip(
            paths,
            labels,
            scores
        ):

            writer.writerow([
                p,
                y,
                f"{s:.8f}"
            ])

    print("\nPredictions saved to:", output_path)


if __name__ == "__main__":
    main()
