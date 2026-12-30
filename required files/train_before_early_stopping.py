
import argparse
import json
import os
import random

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from freqdebias.data import FaceFrameDataset
from freqdebias.model import FreqDebiasNet
from freqdebias.engine import baseline_epoch, freqdebias_epoch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_compatible_checkpoint(model, checkpoint_path, device):
    """
    Load only checkpoint tensors whose names and shapes match
    the current model. This avoids shape-mismatch errors from
    strict=False and reports how much was actually transferred.
    """
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    source_state = checkpoint.get("model", checkpoint)
    target_state = model.state_dict()

    compatible = {}
    shape_mismatches = []
    unexpected = []

    for key, value in source_state.items():
        if key not in target_state:
            unexpected.append(key)
            continue

        if not isinstance(value, torch.Tensor):
            continue

        if value.shape != target_state[key].shape:
            shape_mismatches.append(
                (key, tuple(value.shape), tuple(target_state[key].shape))
            )
            continue

        compatible[key] = value

    if not compatible:
        raise RuntimeError(
            "No compatible tensors found in the baseline checkpoint. "
            "The checkpoint architecture may differ from the current model."
        )

    missing_keys, unexpected_keys = model.load_state_dict(
        compatible,
        strict=False
    )

    loaded_numel = sum(v.numel() for v in compatible.values())
    total_numel = sum(v.numel() for v in target_state.values())
    coverage = 100.0 * loaded_numel / max(total_numel, 1)

    print("\nBaseline checkpoint transfer report")
    print("-----------------------------------")
    print("Checkpoint:", checkpoint_path)
    print("Matching tensors loaded:", len(compatible))
    print("Current model tensors:", len(target_state))
    print("Parameter-element coverage: {:.2f}%".format(coverage))
    print("Missing current-model keys:", len(missing_keys))
    print("Unexpected checkpoint keys:", len(unexpected))
    print("Shape mismatches:", len(shape_mismatches))

    if shape_mismatches:
        print("\nFirst shape mismatches:")
        for item in shape_mismatches[:10]:
            print(item)

    if missing_keys:
        print("\nFirst missing keys:")
        for key in missing_keys[:10]:
            print(key)

    return checkpoint


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/default.yaml"
    )

    parser.add_argument(
        "--stage",
        choices=["baseline", "freqdebias"],
        required=True
    )

    parser.add_argument(
        "--baseline-checkpoint",
        default=None
    )

    parser.add_argument(
        "--run-name",
        default="corrected_v2"
    )

    args = parser.parse_args()

    with open(args.config, "r") as file:
        cfg = yaml.safe_load(file)

    seed_all(cfg["seed"])

    device_name = cfg.get("device", "cuda")

    if device_name == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable; using CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(device_name)

    print("Stage:", args.stage)
    print("Device:", device)
    print("Run name:", args.run_name)

    # Paired views are required only for FreqDebias training.
    train_ds = FaceFrameDataset(
        cfg["data_root"],
        split="train",
        image_size=cfg["image_size"],
        train=True,
        paired_views=(args.stage == "freqdebias")
    )

    # Validation always uses the ordinary single-view format.
    val_ds = FaceFrameDataset(
        cfg["data_root"],
        split="val",
        image_size=cfg["image_size"],
        train=False,
        paired_views=False
    )

    num_workers = cfg.get("num_workers", 0)
    pin_memory = cfg.get(
        "pin_memory",
        device.type == "cuda"
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0)
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0)
    )

    weights_path = cfg.get("imagenet_weights")

    model = FreqDebiasNet(
        pretrained=(args.stage == "baseline"),
        vmf_dim=cfg["freqdebias"]["vmf_dim"],
        imagenet_weights_path=weights_path
    ).to(device)

    # Use a separate output directory to preserve previous experiments.
    out_dir = os.path.join(
        cfg["output_dir"],
        args.run_name,
        args.stage
    )

    os.makedirs(out_dir, exist_ok=True)

    if args.stage == "freqdebias":
        if not args.baseline_checkpoint:
            raise ValueError(
                "--baseline-checkpoint is required for FreqDebias stage."
            )

        if not os.path.isfile(args.baseline_checkpoint):
            raise FileNotFoundError(
                "Baseline checkpoint not found: "
                + args.baseline_checkpoint
            )

        load_compatible_checkpoint(
            model,
            args.baseline_checkpoint,
            device
        )

        stage_cfg = cfg["training"]

    else:
        stage_cfg = cfg["baseline"]

    epochs = stage_cfg["epochs"]
    learning_rate = stage_cfg["lr"]

    weight_decay = stage_cfg.get(
        "weight_decay",
        cfg.get("training", {}).get("weight_decay", 0.0)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    best_val_loss = float("inf")
    history = []

    print("\nDataset information")
    print("-------------------")
    print("Training samples:", len(train_ds))
    print("Validation samples:", len(val_ds))
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Batch size:", cfg["batch_size"])
    print("Epochs:", epochs)
    print("Learning rate:", learning_rate)
    print("Output directory:", out_dir)

    for epoch in range(1, epochs + 1):

        if args.stage == "baseline":
            train_metrics = baseline_epoch(
                model,
                train_loader,
                optimizer,
                device,
                train=True
            )

            val_metrics = baseline_epoch(
                model,
                val_loader,
                None,
                device,
                train=False
            )

        else:
            train_metrics = freqdebias_epoch(
                model,
                train_loader,
                optimizer,
                device,
                cfg["freqdebias"],
                train=True
            )

            val_metrics = freqdebias_epoch(
                model,
                val_loader,
                None,
                device,
                cfg["freqdebias"],
                train=False
            )

        record = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics
        }

        history.append(record)

        print(json.dumps(record, indent=2))

        # Save the latest checkpoint after every epoch.
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": cfg
            },
            os.path.join(out_dir, "last.pt")
        )

        val_loss = val_metrics.get(
            "loss",
            val_metrics.get("total", float("inf"))
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "config": cfg
                },
                os.path.join(out_dir, "best.pt")
            )

            print(
                "New best checkpoint saved. "
                "Validation loss: {:.6f}".format(best_val_loss)
            )

        with open(
            os.path.join(out_dir, "history.json"),
            "w"
        ) as file:
            json.dump(history, file, indent=2)

    print("\nTraining completed.")
    print("Best validation loss:", best_val_loss)
    print("Saved outputs:", out_dir)


if __name__ == "__main__":
    main()
