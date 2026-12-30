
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
from freqdebias.engine import (
    baseline_epoch,
    freqdebias_epoch,
)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_compatible_checkpoint(model, checkpoint_path, device):
    """
    Load matching tensors from the baseline checkpoint
    into the FreqDebias model.
    """

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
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
                (
                    key,
                    tuple(value.shape),
                    tuple(target_state[key].shape),
                )
            )
            continue

        compatible[key] = value

    if not compatible:
        raise RuntimeError(
            "No compatible tensors found in baseline checkpoint."
        )

    missing_keys, _ = model.load_state_dict(
        compatible,
        strict=False,
    )

    loaded_numel = sum(
        value.numel() for value in compatible.values()
    )

    total_numel = sum(
        value.numel() for value in target_state.values()
    )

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

    if missing_keys or unexpected or shape_mismatches:
        raise RuntimeError(
            "Baseline checkpoint transfer was incomplete."
        )

    return checkpoint


def load_freqdebias_checkpoint(model, checkpoint_path, device):
    """
    Strictly load a trained FreqDebias checkpoint.
    """

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if "model" not in checkpoint:
        raise RuntimeError(
            "Expected a checkpoint containing a 'model' state."
        )

    model.load_state_dict(
        checkpoint["model"],
        strict=True,
    )

    print("\nFreqDebias checkpoint loaded")
    print("----------------------------")
    print("Checkpoint:", checkpoint_path)
    print("Source epoch:", checkpoint.get("epoch", "unknown"))
    print("Strict loading: passed")
    print("Model tensors:", len(model.state_dict()))

    return checkpoint


def freeze_teacher(teacher_model):
    """
    Freeze teacher parameters and set evaluation mode.
    """

    teacher_model.eval()

    for parameter in teacher_model.parameters():
        parameter.requires_grad_(False)

    return teacher_model


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/default.yaml",
    )

    parser.add_argument(
        "--stage",
        choices=[
            "baseline",
            "freqdebias",
            "nacr",
            "cp_nacr",
        ],
        required=True,
    )

    parser.add_argument(
        "--baseline-checkpoint",
        default=None,
    )

    parser.add_argument(
        "--freqdebias-checkpoint",
        default=None,
    )

    parser.add_argument(
        "--run-name",
        default="corrected_v2",
    )

    args = parser.parse_args()

    # -------------------------------------------------
    # 1. Load configuration
    # -------------------------------------------------

    with open(args.config, "r") as file:
        cfg = yaml.safe_load(file)

    seed_all(cfg["seed"])

    device_name = cfg.get("device", "cuda")

    if device_name == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable; using CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(device_name)

    print("\nExperiment information")
    print("----------------------")
    print("Stage:", args.stage)
    print("Device:", device)
    print("Run name:", args.run_name)
    print("Dataset:", cfg["data_root"])

    # -------------------------------------------------
    # 2. Validate stage configuration
    # -------------------------------------------------

    if args.stage in ("nacr", "cp_nacr"):

        if "nacr" not in cfg:
            raise ValueError(
                "NACR configuration is missing from the YAML file."
            )

        if not cfg["nacr"].get("enabled", False):
            raise ValueError(
                "NACR is not enabled in the YAML configuration."
            )

        if not args.freqdebias_checkpoint:
            raise ValueError(
                "--freqdebias-checkpoint is required for "
                "NACR and CP-NACR."
            )

        if not os.path.isfile(args.freqdebias_checkpoint):
            raise FileNotFoundError(
                "FreqDebias checkpoint not found: "
                + args.freqdebias_checkpoint
            )

    if args.stage == "cp_nacr":

        clean_distillation_lambda = float(
            cfg["nacr"].get(
                "clean_distillation_lambda",
                0.0,
            )
        )

        if clean_distillation_lambda <= 0:
            raise ValueError(
                "CP-NACR requires a positive "
                "clean_distillation_lambda in the YAML file."
            )

    if args.stage == "freqdebias":

        if not args.baseline_checkpoint:
            raise ValueError(
                "--baseline-checkpoint is required for FreqDebias."
            )

        if not os.path.isfile(args.baseline_checkpoint):
            raise FileNotFoundError(
                "Baseline checkpoint not found: "
                + args.baseline_checkpoint
            )

    # -------------------------------------------------
    # 3. Load training and validation datasets only
    # -------------------------------------------------

    use_paired_views = args.stage in (
        "freqdebias",
        "nacr",
        "cp_nacr",
    )

    train_ds = FaceFrameDataset(
        cfg["data_root"],
        split="train",
        image_size=cfg["image_size"],
        train=True,
        paired_views=use_paired_views,
    )

    val_ds = FaceFrameDataset(
        cfg["data_root"],
        split="val",
        image_size=cfg["image_size"],
        train=False,
        paired_views=False,
    )

    num_workers = cfg.get("num_workers", 0)

    pin_memory = cfg.get(
        "pin_memory",
        device.type == "cuda",
    )

    train_generator = torch.Generator()
    train_generator.manual_seed(cfg["seed"])

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        generator=train_generator,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )

    # -------------------------------------------------
    # 4. Initialize trainable student/model
    # -------------------------------------------------

    model = FreqDebiasNet(
        pretrained=(args.stage == "baseline"),
        vmf_dim=cfg["freqdebias"]["vmf_dim"],
        imagenet_weights_path=cfg.get("imagenet_weights"),
    ).to(device)

    # -------------------------------------------------
    # 5. Output directory
    # -------------------------------------------------

    out_dir = os.path.join(
        cfg["output_dir"],
        args.run_name,
        args.stage,
    )

    os.makedirs(out_dir, exist_ok=True)

    # -------------------------------------------------
    # 6. Load starting checkpoint
    # -------------------------------------------------

    teacher_model = None

    if args.stage == "baseline":

        stage_cfg = cfg["baseline"]
        default_patience = 5

    elif args.stage == "freqdebias":

        load_compatible_checkpoint(
            model,
            args.baseline_checkpoint,
            device,
        )

        stage_cfg = cfg["training"]
        default_patience = 7

    elif args.stage == "nacr":

        load_freqdebias_checkpoint(
            model,
            args.freqdebias_checkpoint,
            device,
        )

        stage_cfg = cfg["training"]
        default_patience = 7

    else:

        # ---------------------------------------------
        # CP-NACR student
        # ---------------------------------------------

        load_freqdebias_checkpoint(
            model,
            args.freqdebias_checkpoint,
            device,
        )

        # ---------------------------------------------
        # CP-NACR teacher
        # ---------------------------------------------

        teacher_model = FreqDebiasNet(
            pretrained=False,
            vmf_dim=cfg["freqdebias"]["vmf_dim"],
            imagenet_weights_path=cfg.get("imagenet_weights"),
        ).to(device)

        load_freqdebias_checkpoint(
            teacher_model,
            args.freqdebias_checkpoint,
            device,
        )

        freeze_teacher(teacher_model)

        print("\nCP-NACR teacher/student setup")
        print("-----------------------------")
        print("Teacher: original FreqDebias checkpoint")
        print("Teacher parameters frozen: yes")
        print("Teacher mode: evaluation")
        print("Student: initialized from same checkpoint")
        print("Student parameters trainable: yes")

        stage_cfg = cfg["training"]
        default_patience = 7

    # -------------------------------------------------
    # 7. Optimizer and early stopping settings
    # -------------------------------------------------

    epochs = int(stage_cfg["epochs"])
    learning_rate = float(stage_cfg["lr"])

    weight_decay = stage_cfg.get(
        "weight_decay",
        cfg.get("training", {}).get("weight_decay", 0.0),
    )

    patience = int(
        stage_cfg.get(
            "early_stopping_patience",
            default_patience,
        )
    )

    min_delta = float(
        stage_cfg.get("min_delta", 0.0001)
    )

    if patience < 1:
        raise ValueError(
            "Early stopping patience must be >= 1."
        )

    if min_delta < 0:
        raise ValueError(
            "min_delta cannot be negative."
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    # -------------------------------------------------
    # 8. Training information
    # -------------------------------------------------

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    print("\nDataset information")
    print("-------------------")
    print("Training samples:", len(train_ds))
    print("Validation samples:", len(val_ds))
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Batch size:", cfg["batch_size"])
    print("Maximum epochs:", epochs)
    print("Learning rate:", learning_rate)
    print("Weight decay:", weight_decay)
    print("Early stopping patience:", patience)
    print("Minimum improvement:", min_delta)
    print("Paired views:", use_paired_views)
    print("Output directory:", out_dir)

    if args.stage in ("nacr", "cp_nacr"):

        print("\nNACR configuration")
        print("------------------")
        print(
            "Corruption types:",
            cfg["nacr"]["corruption_types"],
        )
        print(
            "Random severity:",
            cfg["nacr"]["random_severity"],
        )
        print(
            "Corruption probability:",
            cfg["nacr"]["corruption_probability"],
        )
        print(
            "Consistency lambda:",
            cfg["nacr"]["consistency_lambda"],
        )
        print(
            "Noisy classification lambda:",
            cfg["nacr"]["noisy_classification_lambda"],
        )

    if args.stage == "cp_nacr":

        print(
            "Clean distillation lambda:",
            cfg["nacr"]["clean_distillation_lambda"],
        )

    # -------------------------------------------------
    # 9. Training loop
    # -------------------------------------------------

    for epoch in range(1, epochs + 1):

        print("\nEpoch {}/{}".format(epoch, epochs))

        if args.stage == "baseline":

            train_metrics = baseline_epoch(
                model,
                train_loader,
                optimizer,
                device,
                train=True,
            )

            val_metrics = baseline_epoch(
                model,
                val_loader,
                None,
                device,
                train=False,
            )

        else:

            nacr_cfg = (
                cfg["nacr"]
                if args.stage in ("nacr", "cp_nacr")
                else None
            )

            train_metrics = freqdebias_epoch(
                model,
                train_loader,
                optimizer,
                device,
                cfg["freqdebias"],
                train=True,
                nacr_cfg=nacr_cfg,
                teacher_model=teacher_model,
            )

            val_metrics = freqdebias_epoch(
                model,
                val_loader,
                None,
                device,
                cfg["freqdebias"],
                train=False,
                nacr_cfg=None,
                teacher_model=None,
            )

        # -------------------------------------------------
        # 10. Record metrics
        # -------------------------------------------------

        val_loss = val_metrics.get(
            "loss",
            val_metrics.get("total", float("inf")),
        )

        val_loss = float(val_loss)

        if not np.isfinite(val_loss):
            raise RuntimeError(
                "Validation objective is not finite at epoch {}."
                .format(epoch)
            )

        record = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "selection_metric": "validation_objective",
            "selection_value": val_loss,
        }

        history.append(record)

        print(json.dumps(record, indent=2))

        # -------------------------------------------------
        # 11. Save latest checkpoint
        # -------------------------------------------------

        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": cfg,
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
            },
            os.path.join(out_dir, "last.pt"),
        )

        # -------------------------------------------------
        # 12. Best checkpoint and early stopping
        # -------------------------------------------------

        improved = (
            val_loss < best_val_loss - min_delta
        )

        if improved:

            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "config": cfg,
                    "best_val_loss": best_val_loss,
                },
                os.path.join(out_dir, "best.pt"),
            )

            print(
                "\nNew best checkpoint saved."
                "\nBest validation objective: {:.6f}"
                .format(best_val_loss)
            )

        else:

            epochs_without_improvement += 1

            print(
                "\nNo sufficient validation improvement."
                "\nEpochs without improvement: {}/{}"
                .format(
                    epochs_without_improvement,
                    patience,
                )
            )

        # -------------------------------------------------
        # 13. Save training history
        # -------------------------------------------------

        with open(
            os.path.join(out_dir, "history.json"),
            "w",
        ) as file:

            json.dump(history, file, indent=2)

        # -------------------------------------------------
        # 14. Early stopping
        # -------------------------------------------------

        if epochs_without_improvement >= patience:

            print("\nEarly stopping triggered.")
            print("Stopping epoch:", epoch)
            print("Best epoch:", best_epoch)
            print("Best validation objective:", best_val_loss)

            break

    # -------------------------------------------------
    # 15. Final summary
    # -------------------------------------------------

    print("\nTraining completed.")
    print("-------------------")
    print("Best epoch:", best_epoch)
    print("Best validation objective:", best_val_loss)
    print("Last completed epoch:", history[-1]["epoch"])
    print("Saved outputs:", out_dir)


if __name__ == "__main__":
    main()
