
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def softmax_with_temperature(logits, tau=1.0):
    """Temperature-scaled probability distribution."""

    if tau <= 0:
        raise ValueError("Temperature must be greater than zero.")

    return F.softmax(logits / tau, dim=1)


def kl_consistency(
    logits_synthetic,
    logits_original,
    tau=4.0
):
    """
    KL consistency between synthetic and corresponding original samples.

    The synthetic prediction is treated as the target distribution.
    Gradients flow through the original prediction.
    """

    if logits_synthetic.shape != logits_original.shape:
        raise ValueError("Paired logits must have identical shapes.")

    p_synthetic = softmax_with_temperature(
        logits_synthetic.detach(),
        tau
    )

    log_p_original = F.log_softmax(
        logits_original / tau,
        dim=1
    )

    loss = F.kl_div(
        log_p_original,
        p_synthetic,
        reduction="batchmean"
    )

    return loss * (tau ** 2)


def _spatial_distribution(cams, temperature=1.0):
    """
    Convert CAM maps into spatial probability distributions.
    """

    if temperature <= 0:
        raise ValueError("Temperature must be positive.")

    if cams.ndim != 4:
        raise ValueError("CAM input must have shape [B,C,H,W].")

    b, c, h, w = cams.shape

    values = cams.reshape(b, c, h * w)

    values = values / temperature

    return F.softmax(values, dim=-1)


def js_divergence(
    p,
    q,
    eps=1e-8
):
    """Jensen-Shannon divergence between probability distributions."""

    p = p.clamp_min(eps)
    q = q.clamp_min(eps)

    p = p / p.sum(dim=-1, keepdim=True)
    q = q / q.sum(dim=-1, keepdim=True)

    middle = 0.5 * (p + q)

    log_middle = torch.log(middle.clamp_min(eps))

    kl_pm = (
        p * (
            torch.log(p) - log_middle
        )
    ).sum(dim=-1)

    kl_qm = (
        q * (
            torch.log(q) - log_middle
        )
    ).sum(dim=-1)

    return 0.5 * (kl_pm + kl_qm).mean()


def attention_consistency(
    cams_synthetic,
    cams_original,
    labels=None,
    tau=4.0
):
    """
    Temperature-scaled spatial CAM consistency.

    Only corresponding synthetic/original pairs are compared.
    """

    if cams_synthetic.shape != cams_original.shape:
        raise ValueError("Paired CAM tensors must have identical shapes.")

    p = _spatial_distribution(
        cams_synthetic.detach(),
        temperature=tau
    )

    q = _spatial_distribution(
        cams_original,
        temperature=tau
    )

    if labels is not None:

        labels = labels.long()

        batch_indices = torch.arange(
            labels.shape[0],
            device=labels.device
        )

        p = p[batch_indices, labels]
        q = q[batch_indices, labels]

    return js_divergence(p, q)


def estimate_vmf_parameters(features, eps=1e-6):
    """
    Estimate vMF mean direction and concentration from a batch.

    Features are normalized before estimating the mean resultant vector.
    """

    if features.ndim != 2:
        raise ValueError("Features must have shape [B,D].")

    if features.shape[0] < 2:
        raise ValueError(
            "At least two samples are needed for batch vMF estimation."
        )

    normalized = F.normalize(features, dim=1)

    resultant = normalized.mean(dim=0)

    resultant_length = resultant.norm().clamp(
        min=eps,
        max=1.0 - eps
    )

    mu = F.normalize(
        resultant,
        dim=0
    )

    dim = features.shape[1]

    # Approximation for the concentration of a vMF distribution.
    kappa = (
        resultant_length * (dim - resultant_length ** 2)
        / (1.0 - resultant_length ** 2)
    )

    kappa = kappa.clamp(min=eps, max=1e4)

    return mu, kappa


def _log_vmf_normalizer(kappa, dim):
    """
    Approximate log normalizing constant of a vMF distribution.

    Uses a stable asymptotic approximation for large dimensions.
    """

    kappa = kappa.clamp_min(1e-8)

    nu = dim / 2.0 - 1.0

    # Stable large-order approximation for log I_nu(kappa).
    x = kappa / nu

    root = torch.sqrt(1.0 + x ** 2)

    eta = root + torch.log(
        x / (1.0 + root)
    )

    log_bessel = (
        nu * eta
        - 0.5 * torch.log(
            2.0 * math.pi * nu * root
        )
    )

    return (
        nu * torch.log(kappa)
        - (dim / 2.0) * math.log(2.0 * math.pi)
        - log_bessel
    )


def _vmf_kl(
    mu_p,
    kappa_p,
    mu_q,
    kappa_q
):
    """
    KL divergence KL(vMF_p || vMF_q).
    """

    dim = mu_p.numel()

    mu_p = F.normalize(mu_p, dim=0)
    mu_q = F.normalize(mu_q, dim=0)

    log_cp = _log_vmf_normalizer(kappa_p, dim)
    log_cq = _log_vmf_normalizer(kappa_q, dim)

    nu = dim / 2.0 - 1.0

    # Approximate mean resultant length.
    a_p = torch.clamp(
        1.0 - (dim - 1.0) / (2.0 * kappa_p.clamp_min(1e-5)),
        min=0.0,
        max=1.0
    )

    alignment = torch.dot(mu_p, mu_q)

    kl = (
        log_cp - log_cq
        + kappa_p * a_p
        - kappa_q * a_p * alignment
    )

    return kl.clamp_min(0.0)



def domain_vmf_consistency(
    original_features,
    synthetic_features
):
    """
    Bounded domain-level vMF consistency loss.

    KL direction: synthetic domain || original domain.

    L = KL / (1 + KL)
    """

    if original_features.shape[1] != synthetic_features.shape[1]:
        raise ValueError("Feature dimensions must match.")

    if original_features.shape[0] < 2:
        return original_features.sum() * 0.0

    if synthetic_features.shape[0] < 2:
        return original_features.sum() * 0.0

    mu_o, kappa_o = estimate_vmf_parameters(
        original_features
    )

    mu_s, kappa_s = estimate_vmf_parameters(
        synthetic_features
    )

    kl = _vmf_kl(
        mu_s,
        kappa_s,
        mu_o,
        kappa_o
    )

    return kl / (1.0 + kl)


def classification_loss(logits, labels):
    """Standard classification cross-entropy."""

    return F.cross_entropy(logits, labels)


def total_classification_consistency(
    logits_original,
    logits_synthetic,
    labels_original,
    labels_synthetic,
    tau=4.0
):
    """
    Classification loss for original and synthetic images
    plus consistency loss between paired predictions.
    """

    ce_original = F.cross_entropy(
        logits_original,
        labels_original
    )

    ce_synthetic = F.cross_entropy(
        logits_synthetic,
        labels_synthetic
    )

    consistency = kl_consistency(
        logits_synthetic,
        logits_original,
        tau
    )

    return ce_original + ce_synthetic + consistency
