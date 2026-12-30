
import random
from itertools import islice

import numpy as np
import torch
import yaml

from torch.utils.data import DataLoader

from freqdebias.data import FaceFrameDataset
from freqdebias.model import FreqDebiasNet
from freqdebias.engine import freqdebias_epoch
from train import load_freqdebias_checkpoint


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():

    config_path = "configs/freqdebias_700_v2_cpnacr.yaml"

    checkpoint_path = (
        "outputs_700_8frames_v2/"
        "corrected_v2/freqdebias/best.pt"
    )

    with open(config_path, "r") as file:
        cfg = yaml.safe_load(file)

    seed_all(cfg["seed"])

    device = torch.device(
        "cuda" if (
            cfg.get("device") == "cuda"
            and torch.cuda.is_available()
        ) else "cpu"
    )

    print("\nCP-NACR smoke test")
    print("------------------")
    print("Device:", device)
    print("Checkpoint:", checkpoint_path)

    # ---------------------------------------------
    # 1. Load one training batch
    # ---------------------------------------------

    train_ds = FaceFrameDataset(
        cfg["data_root"],
        split="train",
        image_size=cfg["image_size"],
        train=True,
        paired_views=True,
    )

    loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # ---------------------------------------------
    # 2. Initialize student
    # ---------------------------------------------

    student = FreqDebiasNet(
        pretrained=False,
        vmf_dim=cfg["freqdebias"]["vmf_dim"],
        imagenet_weights_path=cfg.get("imagenet_weights"),
    ).to(device)

    load_freqdebias_checkpoint(
        student,
        checkpoint_path,
        device,
    )

    # ---------------------------------------------
    # 3. Initialize frozen teacher
    # ---------------------------------------------

    teacher = FreqDebiasNet(
        pretrained=False,
        vmf_dim=cfg["freqdebias"]["vmf_dim"],
        imagenet_weights_path=cfg.get("imagenet_weights"),
    ).to(device)

    load_freqdebias_checkpoint(
        teacher,
        checkpoint_path,
        device,
    )

    teacher.eval()

    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    print("\nTeacher/student verification")
    print("---------------------------")
    print(
        "Teacher frozen:",
        all(
            not p.requires_grad
            for p in teacher.parameters()
        ),
    )

    print(
        "Student trainable:",
        any(
            p.requires_grad
            for p in student.parameters()
        ),
    )

    # ---------------------------------------------
    # 4. Save initial parameter copies
    # ---------------------------------------------

    student_before = [
        p.detach().clone()
        for p in student.parameters()
    ]

    teacher_before = [
        p.detach().clone()
        for p in teacher.parameters()
    ]

    # ---------------------------------------------
    # 5. Initialize optimizer
    # ---------------------------------------------

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    # ---------------------------------------------
    # 6. Run exactly one training batch
    # ---------------------------------------------

    print("\nRunning one CP-NACR training batch...")

    metrics = freqdebias_epoch(
        model=student,
        loader=islice(loader, 1),
        optimizer=optimizer,
        device=device,
        cfg=cfg["freqdebias"],
        train=True,
        nacr_cfg=cfg["nacr"],
        teacher_model=teacher,
    )

    # ---------------------------------------------
    # 7. Check parameter updates
    # ---------------------------------------------

    student_change = sum(
        (after.detach() - before).abs().sum().item()
        for before, after in zip(
            student_before,
            student.parameters(),
        )
    )

    teacher_change = sum(
        (after.detach() - before).abs().sum().item()
        for before, after in zip(
            teacher_before,
            teacher.parameters(),
        )
    )

    student_updated = student_change > 0
    teacher_unchanged = teacher_change == 0

    # ---------------------------------------------
    # 8. Check gradients
    # ---------------------------------------------

    student_has_gradients = any(
        p.grad is not None
        for p in student.parameters()
        if p.requires_grad
    )

    teacher_has_no_gradients = all(
        p.grad is None
        for p in teacher.parameters()
    )

    finite_metrics = all(
        np.isfinite(float(value))
        for value in metrics.values()
    )

    # ---------------------------------------------
    # 9. Print results
    # ---------------------------------------------

    print("\nSmoke test metrics")
    print("------------------")

    for name, value in metrics.items():
        print("{}: {:.6f}".format(name, value))

    print("\nVerification results")
    print("--------------------")
    print("Student updated:", student_updated)
    print("Teacher unchanged:", teacher_unchanged)
    print("Student gradients present:", student_has_gradients)
    print("Teacher has no gradients:", teacher_has_no_gradients)
    print("All metrics finite:", finite_metrics)

    if device.type == "cuda":
        print(
            "Peak GPU memory (GB):",
            round(
                torch.cuda.max_memory_allocated() / (1024 ** 3),
                3,
            ),
        )

    # ---------------------------------------------
    # 10. Final result
    # ---------------------------------------------

    checks = [
        student_updated,
        teacher_unchanged,
        student_has_gradients,
        teacher_has_no_gradients,
        finite_metrics,
    ]

    if all(checks):
        print("\nCP-NACR SMOKE TEST PASSED")
    else:
        print("\nCP-NACR SMOKE TEST FAILED")
        raise RuntimeError(
            "One or more CP-NACR checks failed."
        )


if __name__ == "__main__":
    main()
