
import random
import csv
from pathlib import Path

import numpy as np
import torch
import yaml

from torch.utils.data import DataLoader

from freqdebias.data import FaceFrameDataset
from freqdebias.model import FreqDebiasNet
from freqdebias.engine import freqdebias_epoch


CONFIG_PATH = "configs/freqdebias_700_v2_cpnacr.yaml"

CHECKPOINT_PATH = (
    "outputs_700_8frames_v2/"
    "corrected_v2/"
    "freqdebias/"
    "best.pt"
)

NUM_DIAGNOSTIC_BATCHES = 20

OUTPUT_DIR = Path(
    "outputs_700_8frames_v2_cpnacr/"
    "corrected_v2/"
    "gradient_component_diagnostic"
)

CSV_PATH = OUTPUT_DIR / "gradient_component_results.csv"


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():

    print("\n20-Batch Loss Component Gradient Diagnostic")
    print("============================================")

    # -------------------------------------------------
    # 1. Load configuration
    # -------------------------------------------------

    with open(CONFIG_PATH, "r") as file:
        cfg = yaml.safe_load(file)

    seed_all(cfg["seed"])

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if not cfg["nacr"].get("enabled", False):
        raise RuntimeError("NACR must be enabled.")

    if float(
        cfg["nacr"].get("clean_distillation_lambda", 0)
    ) <= 0:
        raise RuntimeError(
            "Clean distillation must be enabled."
        )

    # -------------------------------------------------
    # 2. Load original FreqDebias checkpoint
    # -------------------------------------------------

    checkpoint_file = Path(CHECKPOINT_PATH)

    if not checkpoint_file.exists():
        raise FileNotFoundError(
            "FreqDebias checkpoint not found: "
            + str(checkpoint_file)
        )

    checkpoint = torch.load(
        checkpoint_file,
        map_location=device,
        weights_only=False,
    )

    if "model" not in checkpoint:
        raise RuntimeError(
            "Invalid FreqDebias checkpoint."
        )

    # -------------------------------------------------
    # 3. Load training dataset
    # -------------------------------------------------

    dataset = FaceFrameDataset(
        cfg["data_root"],
        split="train",
        image_size=cfg["image_size"],
        train=True,
        paired_views=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # -------------------------------------------------
    # 4. Initialize student
    # -------------------------------------------------

    student = FreqDebiasNet(
        pretrained=False,
        vmf_dim=cfg["freqdebias"]["vmf_dim"],
        imagenet_weights_path=None,
    ).to(device)

    student.load_state_dict(
        checkpoint["model"],
        strict=True,
    )

    # -------------------------------------------------
    # 5. Initialize frozen teacher
    # -------------------------------------------------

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

    # -------------------------------------------------
    # 6. Capture original student weights
    # -------------------------------------------------

    student_before = {
        name: parameter.detach().clone()
        for name, parameter in student.named_parameters()
    }

    # -------------------------------------------------
    # 7. Define diagnostic metrics
    # -------------------------------------------------

    metric_names = [
        # Original FreqDebias objective
        "gradient_original_freqdebias",

        # Six original objective components
        "gradient_real_classification",
        "gradient_synthetic_classification",
        "gradient_cam",
        "gradient_attention",
        "gradient_sphere_classification",
        "gradient_domain_vmf",

        # NACR / CP-NACR components
        "gradient_noisy_classification",
        "gradient_noisy_consistency",
        "gradient_clean_distillation",
        "gradient_combined_total",

        # Synthetic sample information
        "diagnostic_synthetic_count",

        # Gradient direction comparisons
        "cosine_original_noisy_cls",
        "cosine_original_consistency",
        "cosine_original_distillation",
        "cosine_noisy_cls_consistency",
    ]

    results = {
        name: []
        for name in metric_names
    }

    batch_records = []

    print("Training samples:", len(dataset))
    print(
        "Requested diagnostic batches:",
        NUM_DIAGNOSTIC_BATCHES,
    )

    # -------------------------------------------------
    # 8. Process diagnostic batches
    # -------------------------------------------------

    for batch_index, batch in enumerate(loader):

        if batch_index >= NUM_DIAGNOSTIC_BATCHES:
            break

        metrics = freqdebias_epoch(
            model=student,
            loader=[batch],
            optimizer=None,
            device=device,
            cfg=cfg["freqdebias"],
            train=True,
            nacr_cfg=cfg["nacr"],
            teacher_model=teacher,
            gradient_diagnostic=True,
        )

        record = {
            "batch": batch_index + 1,
        }

        for name in metric_names:

            if name not in metrics:
                raise RuntimeError(
                    "Missing diagnostic metric: " + name
                )

            value = float(metrics[name])

            results[name].append(value)
            record[name] = value

        batch_records.append(record)

        print(
            "\nBatch {}/{}".format(
                batch_index + 1,
                NUM_DIAGNOSTIC_BATCHES,
            )
        )

        print(
            "  Real classification:    {:.6f}".format(
                metrics["gradient_real_classification"]
            )
        )

        print(
            "  Synthetic classification: {:.6f}".format(
                metrics["gradient_synthetic_classification"]
            )
        )

        print(
            "  CAM:                     {:.6f}".format(
                metrics["gradient_cam"]
            )
        )

        print(
            "  Attention:               {:.6f}".format(
                metrics["gradient_attention"]
            )
        )

        print(
            "  Sphere classification:   {:.6f}".format(
                metrics["gradient_sphere_classification"]
            )
        )

        print(
            "  Domain-vMF:              {:.6f}".format(
                metrics["gradient_domain_vmf"]
            )
        )

        print(
            "  Synthetic samples:       {:.0f}".format(
                metrics["diagnostic_synthetic_count"]
            )
        )

        print(
            "  Original total gradient: {:.6f}".format(
                metrics["gradient_original_freqdebias"]
            )
        )

    # -------------------------------------------------
    # 9. Verify batches
    # -------------------------------------------------

    processed_batches = len(batch_records)

    if processed_batches == 0:
        raise RuntimeError(
            "No diagnostic batches were processed."
        )

    # -------------------------------------------------
    # 10. Print summary statistics
    # -------------------------------------------------

    print("\nGradient Summary")
    print("================")

    for name, values in results.items():

        array = np.asarray(
            values,
            dtype=np.float64,
        )

        print("\n{}".format(name))
        print("  Batches:", len(array))
        print("  Mean:   {:.10f}".format(array.mean()))
        print("  Std:    {:.10f}".format(array.std()))
        print("  Min:    {:.10f}".format(array.min()))
        print("  Max:    {:.10f}".format(array.max()))

    # -------------------------------------------------
    # 11. Save batch-wise results to CSV
    # -------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_columns = ["batch"] + metric_names

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=csv_columns,
        )

        writer.writeheader()
        writer.writerows(batch_records)

    print("\nCSV saved:")
    print(CSV_PATH)

    # -------------------------------------------------
    # 12. Verify student weights are unchanged
    # -------------------------------------------------

    changed = []

    for name, parameter in student.named_parameters():

        if not torch.equal(
            parameter.detach(),
            student_before[name],
        ):
            changed.append(name)

    finite = all(
        np.isfinite(value)
        for values in results.values()
        for value in values
    )

    print("\nVerification")
    print("============")
    print("Batches processed:", processed_batches)
    print("All results finite:", finite)
    print("Changed student parameters:", len(changed))
    print("Student weights unchanged:", len(changed) == 0)

    if not finite:
        raise RuntimeError(
            "Non-finite gradient values detected."
        )

    if changed:
        raise RuntimeError(
            "Student parameters unexpectedly changed."
        )

    print("\n20-BATCH COMPONENT DIAGNOSTIC PASSED")


if __name__ == "__main__":
    main()
