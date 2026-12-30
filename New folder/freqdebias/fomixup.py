
import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans


def _frequency_sector_masks(
    h,
    w,
    radial_bins,
    angular_bins,
    device
):
    """Divide the shifted Fourier spectrum into radial/angular sectors."""

    yy, xx = torch.meshgrid(
        torch.arange(h, device=device) - h // 2,
        torch.arange(w, device=device) - w // 2,
        indexing="ij"
    )

    radius = torch.sqrt(
        xx.float() ** 2 + yy.float() ** 2
    )

    angle = torch.atan2(
        yy.float(),
        xx.float()
    )

    rmax = radius.max().clamp_min(1.0)

    rbin = torch.clamp(
        (radius / (rmax + 1e-8) * radial_bins).long(),
        max=radial_bins - 1
    )

    abin = torch.clamp(
        ((angle + math.pi) / (2 * math.pi) * angular_bins).long(),
        max=angular_bins - 1
    )

    masks = []

    for ri in range(radial_bins):
        for ai in range(angular_bins):

            masks.append(
                (
                    (rbin == ri)
                    & (abin == ai)
                ).float()
            )

    return torch.stack(masks, dim=0)


def _cluster_sector_indices(amplitude, masks, k):
    """Cluster frequency sectors using their mean log amplitude."""

    log_amp = torch.log1p(
        amplitude.mean(dim=0)
    )

    values = []

    for mask in masks:

        denom = mask.sum().clamp_min(1.0)

        sector_mean = (
            (log_amp * mask).sum() / denom
        )

        values.append(sector_mean.item())

    values = np.asarray(
        values,
        dtype=np.float32
    ).reshape(-1, 1)

    unique_values = len(np.unique(values))

    n_clusters = min(
        int(k),
        len(values),
        unique_values
    )

    if n_clusters < 1:
        raise ValueError(
            "No valid frequency clusters could be generated."
        )

    labels = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    ).fit_predict(values)

    return [
        np.where(labels == c)[0].tolist()
        for c in range(n_clusters)
    ]


def _make_cluster_masks(
    sectors,
    clusters,
    h,
    w,
    device
):
    """Combine sectors belonging to each K-means cluster."""

    masks = []

    for ids in clusters:

        mask = torch.zeros(
            (h, w),
            device=device
        )

        for idx in ids:

            mask = torch.maximum(
                mask,
                sectors[idx]
            )

        masks.append(mask)

    return masks


def _inverse_fourier(
    amplitude,
    phase
):
    """Reconstruct an RGB image using amplitude and phase."""

    spectrum = amplitude * torch.exp(
        1j * phase
    )

    reconstructed = torch.fft.ifft2(
        torch.fft.ifftshift(
            spectrum,
            dim=(-2, -1)
        ),
        dim=(-2, -1)
    ).real

    return reconstructed


def _denormalize_image(x, mean, std):
    """Convert ImageNet-normalized tensor into RGB intensity range."""

    return (x * std + mean).clamp(0.0, 1.0)


def _normalize_image(x, mean, std):
    """Apply ImageNet normalization."""

    return (x - mean) / std


@torch.no_grad()
def fo_mixup_one(
    xi,
    xj,
    detector,
    cfg
):
    """
    Generate one frequency-domain synthetic fake image.

    xi:
        Primary fake image. Its phase is preserved.

    xj:
        Secondary fake image used for amplitude mixing.

    detector:
        Current detector used for OHEM candidate scoring.

    Returns:
        Synthetic image with the same shape as xi.

    OHEM correction:
        Candidate images are created by filtering xi amplitude
        with each cluster mask before the final xi/xj mixing.
    """

    if xi.ndim != 3 or xj.ndim != 3:
        raise ValueError(
            "xi and xj must have shape [C,H,W]."
        )

    if xi.shape != xj.shape:
        raise ValueError(
            "xi and xj must have identical shapes."
        )

    device = xi.device

    mean = torch.tensor(
        [0.485, 0.456, 0.406],
        device=device,
        dtype=xi.dtype
    )[:, None, None]

    std = torch.tensor(
        [0.229, 0.224, 0.225],
        device=device,
        dtype=xi.dtype
    )[:, None, None]

    # --------------------------------------------------
    # 1. Reverse ImageNet normalization.
    # --------------------------------------------------

    xi_rgb = _denormalize_image(
        xi,
        mean,
        std
    )

    xj_rgb = _denormalize_image(
        xj,
        mean,
        std
    )

    # --------------------------------------------------
    # 2. Fourier transformation.
    # --------------------------------------------------

    fi = torch.fft.fftshift(
        torch.fft.fft2(
            xi_rgb,
            dim=(-2, -1)
        ),
        dim=(-2, -1)
    )

    fj = torch.fft.fftshift(
        torch.fft.fft2(
            xj_rgb,
            dim=(-2, -1)
        ),
        dim=(-2, -1)
    )

    ai = torch.abs(fi)
    pi = torch.angle(fi)

    aj = torch.abs(fj)

    h, w = xi.shape[-2:]

    # --------------------------------------------------
    # 3. Divide frequency spectrum into sectors.
    # --------------------------------------------------

    radial_bins = int(cfg["radial_bins"])
    angular_bins = int(cfg["angular_bins"])

    sectors = _frequency_sector_masks(
        h,
        w,
        radial_bins,
        angular_bins,
        device
    )

    # --------------------------------------------------
    # 4. K-means frequency clustering.
    # --------------------------------------------------

    clusters = _cluster_sector_indices(
        ai,
        sectors,
        cfg["clusters_k"]
    )

    cluster_masks = _make_cluster_masks(
        sectors,
        clusters,
        h,
        w,
        device
    )

    # --------------------------------------------------
    # 5. OHEM candidate generation.
    #
    # Corrected:
    # Filter xi amplitude using each candidate mask.
    # Do NOT mix xi and xj amplitudes at this stage.
    # --------------------------------------------------

    losses = []

    detector_was_training = detector.training

    detector.eval()

    try:

        for mask in cluster_masks:

            mask3 = mask.unsqueeze(0)

            # Keep only the selected frequency region
            # from the primary image xi.
            filtered_amp = ai * mask3

            # Reconstruct candidate using xi phase.
            candidate_rgb = _inverse_fourier(
                filtered_amp,
                pi
            ).clamp(0.0, 1.0)

            candidate = _normalize_image(
                candidate_rgb,
                mean,
                std
            )

            logits = detector(
                candidate.unsqueeze(0)
            )

            loss = F.cross_entropy(
                logits,
                torch.ones(
                    1,
                    dtype=torch.long,
                    device=device
                )
            )

            losses.append(
                loss.item()
            )

    finally:

        # Restore the detector's original mode.
        detector.train(
            detector_was_training
        )

    # --------------------------------------------------
    # 6. Select the hardest frequency masks.
    # --------------------------------------------------

    top_t = min(
        int(cfg["hard_clusters_t"]),
        len(losses)
    )

    if top_t < 1:
        raise ValueError(
            "No valid hard frequency clusters found."
        )

    hard_ids = np.argsort(losses)[-top_t:]

    selected = int(
        np.random.choice(hard_ids)
    )

    selected_mask = cluster_masks[selected]

    mask3 = selected_mask.unsqueeze(0)

    # --------------------------------------------------
    # 7. Final Fo-Mixup amplitude combination.
    #
    # Preserve xi amplitude in selected region.
    # Mix xi and xj amplitudes in complementary region.
    # --------------------------------------------------

    xi_amp_region = ai * mask3

    xi_coeff = np.random.uniform(
        cfg["xi_min"],
        cfg["xi_max"]
    )

    xi_xj_mix = (
        (1.0 - xi_coeff) * ai
        + xi_coeff * aj
    )

    mixed_amp = (
        xi_amp_region
        + xi_xj_mix * (1.0 - mask3)
    )

    # --------------------------------------------------
    # 8. Amplitude perturbation.
    # --------------------------------------------------

    amplitude_noise = (
        torch.randn_like(mixed_amp)
        * cfg["amplitude_noise_std"]
    )

    mixed_amp = (
        mixed_amp * (1.0 + amplitude_noise)
    ).clamp_min(0.0)

    # --------------------------------------------------
    # 9. Reconstruct using original xi phase.
    # --------------------------------------------------

    reconstructed = _inverse_fourier(
        mixed_amp,
        pi
    ).clamp(0.0, 1.0)

    return _normalize_image(
        reconstructed,
        mean,
        std
    )


@torch.no_grad()
def fo_mixup_batch(
    images,
    labels,
    detector,
    cfg
):
    """
    Generate synthetic fake images from a training batch.

    Returns:
        synthetic_images:
            [N,C,H,W]

        synthetic_labels:
            [N]

        source_indices:
            [N]

    source_indices[i] identifies the original xi image
    used to generate synthetic_images[i].
    """

    if images.ndim != 4:
        raise ValueError(
            "images must have shape [B,C,H,W]."
        )

    if labels.ndim != 1:
        raise ValueError(
            "labels must have shape [B]."
        )

    if images.shape[0] != labels.shape[0]:
        raise ValueError(
            "Image and label batch sizes must match."
        )

    if cfg["radial_bins"] < 1:
        raise ValueError(
            "radial_bins must be at least 1."
        )

    if cfg["angular_bins"] < 1:
        raise ValueError(
            "angular_bins must be at least 1."
        )

    fake_ids = torch.where(
        labels == 1
    )[0].tolist()

    empty_images = images.new_empty(
        (0, *images.shape[1:])
    )

    empty_labels = torch.empty(
        0,
        dtype=torch.long,
        device=images.device
    )

    empty_indices = torch.empty(
        0,
        dtype=torch.long,
        device=images.device
    )

    if len(fake_ids) < 2:
        return (
            empty_images,
            empty_labels,
            empty_indices
        )

    count = min(
        len(fake_ids),
        int(cfg["max_synthetic_per_batch"])
    )

    if count < 1:
        return (
            empty_images,
            empty_labels,
            empty_indices
        )

    chosen = np.random.choice(
        fake_ids,
        size=count,
        replace=False
    )

    perm = np.random.permutation(chosen)

    generated = []
    source_indices = []

    for a, b in zip(chosen, perm):

        a = int(a)
        b = int(b)

        # Avoid using the same image for both inputs.
        if a == b:

            position = fake_ids.index(a)

            b = fake_ids[
                (position + 1) % len(fake_ids)
            ]

        synthetic = fo_mixup_one(
            images[a],
            images[b],
            detector,
            cfg
        )

        generated.append(synthetic)

        # Preserve the primary xi index for paired losses.
        source_indices.append(a)

    synthetic_images = torch.stack(
        generated,
        dim=0
    )

    synthetic_labels = torch.ones(
        len(generated),
        dtype=torch.long,
        device=images.device
    )

    source_indices = torch.tensor(
        source_indices,
        dtype=torch.long,
        device=images.device
    )

    return (
        synthetic_images,
        synthetic_labels,
        source_indices
    )
