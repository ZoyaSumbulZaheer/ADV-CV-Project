
import copy
import itertools
from pathlib import Path

import torch
import yaml

from torch.utils.data import DataLoader

from freqdebias.model import FreqDebiasNet
from freqdebias.data import FaceFrameDataset
from freqdebias.engine import freqdebias_epoch


CONFIG_PATH = "configs/freqdebias_700_v2_cpnacr.yaml"

FREQDEBIAS_CHECKPOINT = (
    "outputs_700_8frames_v2/corrected_v2/"
    "freqdebias/best.pt"
)


def main():

    print("=" * 65)
    print("FROZEN-BN CP-NACR SMOKE TEST")
    print("=" * 65)

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    device_name = cfg.get("device", "cpu")

    device = torch.device(
        device_name
        if device_name == "cpu" or torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    checkpoint_path = Path(FREQDEBIAS_CHECKPOINT)

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    state = checkpoint["model"]

    # --------------------------------------------------
    # Create student and teacher
    # --------------------------------------------------

    student = FreqDebiasNet(
        pretrained=False,
        vmf_dim=cfg["freqdebias"]["vmf_dim"],
        imagenet_weights_path=None,
    ).to(device)

    teacher = FreqDebiasNet(
        pretrained=False,
        vmf_dim=cfg["freqdebias"]["vmf_dim"],
        imagenet_weights_path=None,
    ).to(device)

    student.load_state_dict(state, strict=True)
    teacher.load_state_dict(state, strict=True)

    teacher.eval()

    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    # --------------------------------------------------
    # Capture initial BatchNorm buffers
    # --------------------------------------------------

    def get_bn_buffers(model):

        result = {}

        for module_name, module in model.named_modules():

            if isinstance(
                module,
                torch.nn.modules.batchnorm._BatchNorm,
            ):

                for buffer_name in (
                    "running_mean",
                    "running_var",
                    "num_batches_tracked",
                ):

                    buffer = getattr(module, buffer_name, None)

                    if buffer is not None:

                        key = f"{module_name}.{buffer_name}"

                        result[key] = buffer.detach().clone()

        return result

    bn_before = get_bn_buffers(student)

    teacher_before = {
        key: value.detach().clone()
        for key, value in teacher.state_dict().items()
    }

    print("BatchNorm buffers captured:", len(bn_before))

    if not bn_before:
        raise RuntimeError("No BatchNorm buffers found.")

    # --------------------------------------------------
    # Prepare paired-view training data
    # --------------------------------------------------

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
        pin_memory=device.type == "cuda",
    )

    one_batch_loader = itertools.islice(loader, 1)

    print("Training samples:", len(dataset))

    # --------------------------------------------------
    # Optimizer
    # --------------------------------------------------

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    # --------------------------------------------------
    # Run exactly one training batch
    # --------------------------------------------------

    metrics = freqdebias_epoch(
        model=student,
        loader=one_batch_loader,
        optimizer=optimizer,
        device=device,
        cfg={
            **cfg["freqdebias"],
            "grad_clip": cfg["training"].get(
                "grad_clip",
                5.0,
            ),
        },
        train=True,
        nacr_cfg=cfg["nacr"],
        teacher_model=teacher,
    )

    # --------------------------------------------------
    # Verify BatchNorm statistics
    # --------------------------------------------------

    bn_after = get_bn_buffers(student)

    changed_bn = []

    for key in bn_before:

        if not torch.equal(bn_before[key], bn_after[key]):
            changed_bn.append(key)

    # --------------------------------------------------
    # Verify affine parameter gradients
    # --------------------------------------------------

    affine_parameters = []
    affine_gradients = []

    for module_name, module in student.named_modules():

        if isinstance(
            module,
            torch.nn.modules.batchnorm._BatchNorm,
        ):

            if module.weight is not None:
                affine_parameters.append(
                    (module_name + ".weight", module.weight)
                )

            if module.bias is not None:
                affine_parameters.append(
                    (module_name + ".bias", module.bias)
                )

    for name, parameter in affine_parameters:

        if parameter.grad is not None:
            affine_gradients.append(name)

    # --------------------------------------------------
    # Verify teacher unchanged
    # --------------------------------------------------

    teacher_after = teacher.state_dict()

    teacher_changed = []

    for key, original in teacher_before.items():

        if not torch.equal(original, teacher_after[key]):
            teacher_changed.append(key)

    # --------------------------------------------------
    # Report
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("SMOKE TEST RESULTS")
    print("=" * 65)

    print("BatchNorm buffers:", len(bn_before))
    print("Changed BatchNorm buffers:", len(changed_bn))

    print(
        "BatchNorm statistics unchanged:",
        len(changed_bn) == 0,
    )

    print(
        "BatchNorm affine parameters:",
        len(affine_parameters),
    )

    print(
        "BatchNorm affine parameters with gradients:",
        len(affine_gradients),
    )

    print(
        "At least one affine gradient:",
        len(affine_gradients) > 0,
    )

    print("Teacher changed tensors:", len(teacher_changed))
    print("Teacher unchanged:", len(teacher_changed) == 0)

    print("\nTraining metrics:")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    finite_metrics = all(
        torch.isfinite(torch.tensor(float(value))).item()
        for value in metrics.values()
    )

    print("\nAll metrics finite:", finite_metrics)

    passed = (
        len(changed_bn) == 0
        and len(affine_gradients) > 0
        and len(teacher_changed) == 0
        and finite_metrics
    )

    print("\n" + "=" * 65)

    if passed:
        print("FROZEN-BN SMOKE TEST PASSED")
    else:
        print("FROZEN-BN SMOKE TEST FAILED")

    print("=" * 65)

    if not passed:
        raise RuntimeError(
            "Frozen-BN verification failed. Do not start training."
        )


if __name__ == "__main__":
    main()
