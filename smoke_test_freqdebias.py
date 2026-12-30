
import os
import yaml
import torch

from torch.utils.data import DataLoader, Subset

from freqdebias.data import FaceFrameDataset
from freqdebias.model import FreqDebiasNet
from freqdebias.engine import freqdebias_epoch


def main():

    print("\n========== FREQDEBIAS SMOKE TEST ==========\n")

    config_path = "configs/pilot.yaml"
    checkpoint_path = "outputs_pilot/baseline/best.pt"

    # -----------------------------------------
    # 1. Load configuration
    # -----------------------------------------

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(
        cfg["device"]
        if cfg["device"] == "cpu" or torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # -----------------------------------------
    # 2. Check baseline checkpoint
    # -----------------------------------------

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Baseline checkpoint not found: {checkpoint_path}"
        )

    print("\nLoading baseline checkpoint...")

    # -----------------------------------------
    # 3. Load pilot training dataset
    # -----------------------------------------

    train_ds = FaceFrameDataset(
        root=cfg["data_root"],
        split="train",
        image_size=cfg["image_size"],
        train=True
    )

    print("Training dataset size:", len(train_ds))

    # Dataset labels:
    # 0 = real
    # 1 = fake

    real_indices = [
        i for i, (_, label) in enumerate(train_ds.samples)
        if label == 0
    ]

    fake_indices = [
        i for i, (_, label) in enumerate(train_ds.samples)
        if label == 1
    ]

    if len(real_indices) < 2 or len(fake_indices) < 2:
        raise RuntimeError(
            "Pilot dataset must contain at least two real "
            "and two fake images."
        )

    # Select two real and two fake frames.
    selected_indices = (
        real_indices[:2]
        + fake_indices[:2]
    )

    selected_ds = Subset(
        train_ds,
        selected_indices
    )

    loader = DataLoader(
        selected_ds,
        batch_size=4,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    print("Selected samples: 2 real + 2 fake")

    # -----------------------------------------
    # 4. Load one batch
    # -----------------------------------------

    batch = next(iter(loader))

    images, labels, paths = batch

    images = images.to(device)
    labels = labels.to(device)

    print("\nInput batch shape:", tuple(images.shape))
    print("Labels:", labels.tolist())

    assert images.shape == (4, 3, 256, 256)
    assert int((labels == 0).sum()) == 2
    assert int((labels == 1).sum()) == 2

    # -----------------------------------------
    # 5. Construct model
    # -----------------------------------------

    print("\nCreating FreqDebias model...")

    model = FreqDebiasNet(
        pretrained=False,
        vmf_dim=cfg["freqdebias"]["vmf_dim"]
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model"],
        strict=True
    )

    print("Baseline checkpoint loaded strictly.")

    # -----------------------------------------
    # 6. Create optimizer
    # -----------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"]
    )

    print("Optimizer:", type(optimizer).__name__)

    # -----------------------------------------
    # 7. Run exactly one training batch
    # -----------------------------------------

    print("\nStarting one-batch FreqDebias training...")
    print("Fo-Mixup and all training losses will execute.")

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model.train()

    results = freqdebias_epoch(
        model=model,
        loader=[batch],
        optimizer=optimizer,
        device=device,
        cfg=cfg["freqdebias"],
        train=True
    )

    # -----------------------------------------
    # 8. Verify results
    # -----------------------------------------

    print("\n========== SMOKE TEST RESULTS ==========\n")

    for name, value in results.items():

        print(f"{name}: {value:.6f}")

        if not torch.isfinite(torch.tensor(value)):
            raise RuntimeError(
                f"Non-finite loss detected: {name} = {value}"
            )

    if device.type == "cuda":

        peak_memory = (
            torch.cuda.max_memory_allocated() / (1024 ** 3)
        )

        print(
            f"\nPeak GPU memory allocated: {peak_memory:.2f} GB"
        )

    print("\nModel training mode:", model.training)

    assert model.training

    print("\nFREQDEBIAS ONE-BATCH SMOKE TEST PASSED")

    print(
        "No checkpoint or training-history files were modified "
        "by this script."
    )


if __name__ == "__main__":
    main()
