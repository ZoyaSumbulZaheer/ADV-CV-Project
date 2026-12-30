
import random

import numpy as np
import torch
import yaml

from torch.utils.data import DataLoader

from freqdebias.data import FaceFrameDataset
from freqdebias.model import FreqDebiasNet
from freqdebias.engine import freqdebias_epoch


CONFIG_PATH = "configs/freqdebias_700_v2_cpnacr.yaml"

FREQDEBIAS_CHECKPOINT = (
    "outputs_700_8frames_v2/"
    "corrected_v2/"
    "freqdebias/"
    "best.pt"
)


def seed_all(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():

    print("\nGradient diagnostic")
    print("===================")

    # ---------------------------------------------
    # 1. Load configuration
    # ---------------------------------------------

    with open(CONFIG_PATH, "r") as file:
        cfg = yaml.safe_load(file)

    seed_all(cfg["seed"])

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Configuration:", CONFIG_PATH)

    if not cfg["nacr"].get("enabled", False):
        raise RuntimeError(
            "NACR must be enabled in the configuration."
        )

    if float(
        cfg["nacr"].get("clean_distillation_lambda", 0.0)
    ) <= 0:
        raise RuntimeError(
            "A positive clean_distillation_lambda is required."
        )

    # ---------------------------------------------
    # 2. Check original FreqDebias checkpoint
    # ---------------------------------------------

    checkpoint = torch.load(
        FREQDEBIAS_CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    if "model" not in checkpoint:
        raise RuntimeError(
            "Invalid FreqDebias checkpoint."
        )

    print("\nOriginal FreqDebias checkpoint")
    print("--------------------------------")
    print("Path:", FREQDEBIAS_CHECKPOINT)
    print("Epoch:", checkpoint.get("epoch", "unknown"))

    # ---------------------------------------------
    # 3. Load training dataset
    # ---------------------------------------------

    train_dataset = FaceFrameDataset(
        cfg["data_root"],
        split="train",
        image_size=cfg["image_size"],
        train=True,
        paired_views=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    print("\nDataset information")
    print("-------------------")
    print("Training samples:", len(train_dataset))
    print("Batch size:", cfg["batch_size"])

    # ---------------------------------------------
    # 4. Initialize student
    # ---------------------------------------------

    student = FreqDebiasNet(
        pretrained=False,
        vmf_dim=cfg["freqdebias"]["vmf_dim"],
        imagenet_weights_path=None,
    ).to(device)

    student.load_state_dict(
        checkpoint["model"],
        strict=True,
    )

    student.train()

    # ---------------------------------------------
    # 5. Initialize frozen teacher
    # ---------------------------------------------

    teacher = FreqDebiasNet(
        pretrained=False,
        vmf_dim=cfg["freqdebias"]["vmf_dim"],
        imagenet_weights_path=None,
    ).to(device)

    teacher.load_state_dict(
        checkpoint["model"],
        strict=True,
    )

    teacher.eval()

    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    print("\nTeacher/student setup")
    print("---------------------")
    print("Student initialized from FreqDebias: yes")
    print("Teacher initialized from FreqDebias: yes")
    print("Teacher frozen: yes")
    print("Student trainable: yes")

    # ---------------------------------------------
    # 6. Capture student parameters before diagnosis
    # ---------------------------------------------

    parameters_before = {
        name: parameter.detach().clone()
        for name, parameter in student.named_parameters()
    }

    # ---------------------------------------------
    # 7. Run one-batch gradient diagnostic
    # ---------------------------------------------

    print("\nRunning one-batch gradient diagnostic...")

    metrics = freqdebias_epoch(
        model=student,
        loader=train_loader,
        optimizer=None,
        device=device,
        cfg=cfg["freqdebias"],
        train=True,
        nacr_cfg=cfg["nacr"],
        teacher_model=teacher,
        gradient_diagnostic=True,
    )

    # ---------------------------------------------
    # 8. Verify no parameter updates occurred
    # ---------------------------------------------

    changed_parameters = []

    for name, parameter in student.named_parameters():

        if not torch.equal(
            parameter.detach(),
            parameters_before[name],
        ):
            changed_parameters.append(name)

    # ---------------------------------------------
    # 9. Display gradient results
    # ---------------------------------------------

    diagnostic_names = [
        "gradient_original_freqdebias",
        "gradient_noisy_classification",
        "gradient_noisy_consistency",
        "gradient_clean_distillation",
        "gradient_combined_total",
    ]

    print("\nGradient results")
    print("================")

    for name in diagnostic_names:

        value = metrics.get(name, float("nan"))

        print(
            "{}: {:.10f}".format(
                name,
                value,
            )
        )

    # ---------------------------------------------
    # 10. Validate results
    # ---------------------------------------------

    finite = all(
        np.isfinite(metrics.get(name, float("nan")))
        for name in diagnostic_names
    )

    print("\nDiagnostic verification")
    print("------------------------")
    print("All gradient values finite:", finite)
    print("Changed student parameters:", len(changed_parameters))
    print("Student weights unchanged:", len(changed_parameters) == 0)

    if changed_parameters:
        print("Changed parameter examples:", changed_parameters[:10])

    if not finite:
        raise RuntimeError(
            "Non-finite gradient values detected."
        )

    if changed_parameters:
        raise RuntimeError(
            "Student parameters changed during diagnostic."
        )

    print("\nGRADIENT DIAGNOSTIC PASSED")


if __name__ == "__main__":
    main()
