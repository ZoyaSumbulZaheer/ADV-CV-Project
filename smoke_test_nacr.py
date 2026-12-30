
import itertools
import yaml
import torch

from torch.utils.data import DataLoader

from freqdebias.data import FaceFrameDataset
from freqdebias.model import FreqDebiasNet
from freqdebias.engine import freqdebias_epoch


CONFIG_PATH = "configs/freqdebias_700_v2_nacr.yaml"

CHECKPOINT_PATH = (
    "outputs_700_8frames_v2/"
    "corrected_v2/freqdebias/best.pt"
)


def main():

    with open(CONFIG_PATH, "r") as file:
        cfg = yaml.safe_load(file)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    device = torch.device("cuda")

    print("Device:", torch.cuda.get_device_name(0))

    # Load the existing FreqDebias checkpoint.
    model = FreqDebiasNet(
        pretrained=False,
        vmf_dim=cfg["freqdebias"]["vmf_dim"],
        imagenet_weights_path=cfg.get("imagenet_weights"),
    ).to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model"],
        strict=True,
    )

    print("FreqDebias checkpoint loaded.")
    print("Checkpoint epoch:", checkpoint["epoch"])

    # Load only the training dataset.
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
        pin_memory=True,
    )

    # Select only one batch.
    one_batch = list(itertools.islice(loader, 1))

    if not one_batch:
        raise RuntimeError("No training batch was loaded.")

    print("Training dataset loaded:", len(dataset))
    print("Smoke-test batch size:", cfg["batch_size"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    torch.cuda.reset_peak_memory_stats()

    print("\nRunning one NACR training batch...")

    metrics = freqdebias_epoch(
        model,
        one_batch,
        optimizer,
        device,
        cfg["freqdebias"],
        train=True,
        nacr_cfg=cfg["nacr"],
    )

    torch.cuda.synchronize()

    print("\nNACR smoke test completed.")
    print("---------------------------")

    for name, value in metrics.items():
        print("{}: {:.6f}".format(name, value))

    peak_memory = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
    )

    print("\nPeak GPU memory: {:.2f} GB".format(peak_memory))
    print("CUDA memory allocated successfully.")
    print("No checkpoint was saved by this smoke test.")


if __name__ == "__main__":
    main()
