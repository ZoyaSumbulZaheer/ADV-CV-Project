
"""Noise corruption utilities for FreqDebias robustness evaluation.

Input:
    ImageNet-normalized RGB tensor, shape [C,H,W] or [B,C,H,W].

Output:
    Corrupted ImageNet-normalized tensor with the same shape.

Supported corruptions:
    - Gaussian noise
    - Salt-and-pepper noise
    - Speckle noise
"""

import torch


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


SEVERITY_LEVELS = {
    "gaussian": (5 / 255, 10 / 255, 20 / 255),
    "salt_pepper": (0.01, 0.03, 0.05),
    "speckle": (0.05, 0.10, 0.20),
}


def denormalize(images):
    """Convert ImageNet-normalized images to the [0,1] RGB range."""

    if images.ndim not in (3, 4):
        raise ValueError(
            f"Expected CHW or BCHW tensor, received shape {tuple(images.shape)}"
        )

    if images.shape[-3] != 3:
        raise ValueError("Expected 3-channel RGB images.")

    mean = torch.tensor(
        IMAGENET_MEAN,
        device=images.device,
        dtype=images.dtype
    ).view(1, 3, 1, 1)

    std = torch.tensor(
        IMAGENET_STD,
        device=images.device,
        dtype=images.dtype
    ).view(1, 3, 1, 1)

    if images.ndim == 3:
        mean = mean.squeeze(0)
        std = std.squeeze(0)

    return images * std + mean


def renormalize(images):
    """Apply ImageNet normalization to RGB images in the [0,1] range."""

    mean = torch.tensor(
        IMAGENET_MEAN,
        device=images.device,
        dtype=images.dtype
    ).view(1, 3, 1, 1)

    std = torch.tensor(
        IMAGENET_STD,
        device=images.device,
        dtype=images.dtype
    ).view(1, 3, 1, 1)

    if images.ndim == 3:
        mean = mean.squeeze(0)
        std = std.squeeze(0)

    return (images - mean) / std


def _make_generator(device, seed):
    """Create a reproducible random generator."""

    if seed is None:
        return None

    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    return generator


def gaussian_noise(images, severity, generator=None):
    """Add Gaussian noise with the specified standard deviation."""

    noise = torch.randn(
        images.shape,
        device=images.device,
        dtype=images.dtype,
        generator=generator
    )

    return images + severity * noise



def salt_pepper_noise(images, severity, generator=None):
    """Replace randomly selected RGB pixels with black or white.

    Severity is the total probability of pixel corruption.
    Half of corrupted pixels become black and half become white.
    All three RGB channels of a selected pixel are changed together.
    """

    if not 0.0 <= severity <= 1.0:
        raise ValueError(
            "Salt-and-pepper severity must be between 0 and 1."
        )

    # One random value per pixel, shared across RGB channels.
    random_values = torch.rand(
        (images.shape[0], 1, images.shape[2], images.shape[3]),
        device=images.device,
        generator=generator,
    )

    salt_mask = random_values < (severity / 2)
    pepper_mask = (
        (random_values >= severity / 2)
        & (random_values < severity)
    )

    corrupted = torch.where(
        salt_mask,
        torch.ones_like(images),
        images,
    )

    corrupted = torch.where(
        pepper_mask,
        torch.zeros_like(images),
        corrupted,
    )

    return corrupted



def speckle_noise(images, severity, generator=None):
    """Apply multiplicative Gaussian speckle noise."""

    noise = torch.randn(
        images.shape,
        device=images.device,
        dtype=images.dtype,
        generator=generator
    )

    return images + images * severity * noise


def apply_corruption(
    images,
    corruption="gaussian",
    severity=10 / 255,
    seed=None
):
    """Apply a selected corruption to normalized RGB images.

    Args:
        images:
            ImageNet-normalized CHW or BCHW tensor.
        corruption:
            'gaussian', 'salt_pepper', or 'speckle'.
        severity:
            Noise strength. See SEVERITY_LEVELS.
        seed:
            Optional random seed for reproducibility.

    Returns:
        Corrupted ImageNet-normalized tensor.
    """

    if corruption not in SEVERITY_LEVELS:
        raise ValueError(
            f"Unknown corruption '{corruption}'. "
            f"Choose from {list(SEVERITY_LEVELS.keys())}."
        )

    if severity < 0:
        raise ValueError("Severity cannot be negative.")

    original_shape = images.shape

    was_unbatched = images.ndim == 3

    if was_unbatched:
        images = images.unsqueeze(0)

    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("Expected RGB tensor with shape CHW or BCHW.")

    # Convert normalized images into RGB [0,1].
    rgb = denormalize(images)
    rgb = rgb.clamp(0.0, 1.0)

    generator = _make_generator(images.device, seed)

    if corruption == "gaussian":
        corrupted = gaussian_noise(rgb, severity, generator)

    elif corruption == "salt_pepper":
        corrupted = salt_pepper_noise(rgb, severity, generator)

    elif corruption == "speckle":
        corrupted = speckle_noise(rgb, severity, generator)

    # Keep valid RGB image values.
    corrupted = corrupted.clamp(0.0, 1.0)

    # Return to the original model input normalization.
    result = renormalize(corrupted)

    if was_unbatched:
        result = result.squeeze(0)

    assert result.shape == original_shape

    return result
