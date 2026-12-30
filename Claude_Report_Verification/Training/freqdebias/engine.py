
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from .losses import (
    kl_consistency,
    attention_consistency,
    domain_vmf_consistency,
)

from .corruptions import (
    apply_corruption,
    SEVERITY_LEVELS,
)


def _unpack_batch(batch, device):
    """Support standard and paired-view batches."""

    if len(batch) == 3:
        images, labels, _ = batch
        view2 = None

    elif len(batch) == 4:
        images, view2, labels, _ = batch
        view2 = view2.to(device, non_blocking=True)

    else:
        raise ValueError(
            f"Unexpected batch format: received {len(batch)} items."
        )

    images = images.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)

    return images, view2, labels


def _freeze_batchnorm_running_stats(model):
    """Freeze BatchNorm running statistics, not affine parameters."""

    frozen_layers = 0

    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
            frozen_layers += 1

    return frozen_layers


def _confidence_filter(
    images,
    labels,
    source_indices,
    model,
    fraction,
):
    """Keep the lowest-entropy synthetic samples."""

    if not 0.0 < fraction <= 1.0:
        raise ValueError(
            "confidence_lambda must be in the interval (0, 1]."
        )

    if len(images) == 0:
        return images, labels, source_indices

    was_training = model.training
    model.eval()

    try:
        with torch.no_grad():
            probabilities = F.softmax(model(images), dim=1)

            entropy = -(
                probabilities
                * probabilities.clamp_min(1e-8).log()
            ).sum(dim=1)

            keep_count = max(
                1,
                int(round(len(images) * fraction)),
            )

            keep = torch.argsort(entropy)[:keep_count]

    finally:
        model.train(was_training)

    return images[keep], labels[keep], source_indices[keep]


def _classification_pair_loss(out_a, out_b, labels):
    """Average supervised classification loss across two real views."""

    loss_a = F.cross_entropy(out_a["logits"], labels)
    loss_b = F.cross_entropy(out_b["logits"], labels)

    return 0.5 * (loss_a + loss_b)


def _nacr_prediction_consistency(
    clean_logits,
    noisy_logits,
    temperature=4.0,
):
    """Prediction consistency with detached clean predictions."""

    clean_target = F.softmax(
        clean_logits.detach() / temperature,
        dim=1,
    )

    noisy_log_probs = F.log_softmax(
        noisy_logits / temperature,
        dim=1,
    )

    loss = F.kl_div(
        noisy_log_probs,
        clean_target,
        reduction="batchmean",
    )

    return loss * (temperature ** 2)


def _clean_distillation_loss(
    teacher_logits,
    student_logits,
    temperature=4.0,
):
    """Preserve the original FreqDebias teacher's clean predictions."""

    teacher_target = F.softmax(
        teacher_logits.detach() / temperature,
        dim=1,
    )

    student_log_probs = F.log_softmax(
        student_logits / temperature,
        dim=1,
    )

    loss = F.kl_div(
        student_log_probs,
        teacher_target,
        reduction="batchmean",
    )

    return loss * (temperature ** 2)


def _make_nacr_noisy_view(images, nacr_cfg):
    """Generate a noisy copy using configured corruption types."""

    corruption_types = nacr_cfg.get(
        "corruption_types",
        ["gaussian", "salt_pepper", "speckle"],
    )

    if not corruption_types:
        raise ValueError("NACR corruption_types cannot be empty.")

    for corruption in corruption_types:
        if corruption not in SEVERITY_LEVELS:
            raise ValueError(
                f"Unsupported NACR corruption: {corruption}"
            )

    corruption_probability = float(
        nacr_cfg.get("corruption_probability", 1.0)
    )

    if not 0.0 <= corruption_probability <= 1.0:
        raise ValueError(
            "corruption_probability must be between 0 and 1."
        )

    if random.random() >= corruption_probability:
        return None, None

    corruption = random.choice(corruption_types)
    severity_levels = SEVERITY_LEVELS[corruption]

    if nacr_cfg.get("random_severity", True):
        severity = random.choice(severity_levels)
    else:
        severity = severity_levels[0]

    noisy_images = apply_corruption(
        images.detach(),
        corruption=corruption,
        severity=severity,
    )

    return noisy_images, corruption


def _calculate_gradients(loss, parameters):
    """Calculate gradients without modifying model parameters."""

    return torch.autograd.grad(
        outputs=loss,
        inputs=parameters,
        retain_graph=True,
        allow_unused=True,
    )


def _gradient_norm_from_values(gradients):
    """Calculate global L2 norm from an existing gradient tuple."""

    squared_norm = 0.0

    for gradient in gradients:
        if gradient is not None:
            squared_norm += (
                gradient.detach()
                .float()
                .pow(2)
                .sum()
                .item()
            )

    return squared_norm ** 0.5


def _calculate_gradient_norm(
    loss,
    parameters,
    retain_graph=True,
):
    """Calculate global L2 gradient norm without updating parameters."""

    gradients = torch.autograd.grad(
        outputs=loss,
        inputs=parameters,
        retain_graph=retain_graph,
        allow_unused=True,
    )

    return _gradient_norm_from_values(gradients)


def _gradient_cosine_similarity(gradients_a, gradients_b):
    """Calculate cosine similarity between two gradient vectors."""

    dot_product = None
    norm_a_squared = None
    norm_b_squared = None

    for grad_a, grad_b in zip(gradients_a, gradients_b):
        if grad_a is None or grad_b is None:
            continue

        a = grad_a.detach().float()
        b = grad_b.detach().float()

        current_dot = torch.sum(a * b)
        current_norm_a = torch.sum(a * a)
        current_norm_b = torch.sum(b * b)

        if dot_product is None:
            dot_product = current_dot
            norm_a_squared = current_norm_a
            norm_b_squared = current_norm_b
        else:
            dot_product = dot_product + current_dot
            norm_a_squared = norm_a_squared + current_norm_a
            norm_b_squared = norm_b_squared + current_norm_b

    if dot_product is None:
        return 0.0

    denominator = torch.sqrt(norm_a_squared * norm_b_squared)

    if denominator.item() < 1e-20:
        return 0.0

    return float((dot_product / denominator).item())


def baseline_epoch(
    model,
    loader,
    optimizer,
    device,
    train=True,
):
    model.train(train)

    total_loss = 0.0
    correct = 0
    count = 0

    context = torch.enable_grad() if train else torch.no_grad()

    with context:
        for batch in tqdm(loader, leave=False):
            images, _, labels = _unpack_batch(batch, device)

            logits = model(images)
            loss = F.cross_entropy(logits, labels)

            if train:
                if optimizer is None:
                    raise ValueError(
                        "An optimizer is required for baseline training."
                    )

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size

            correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()

            count += batch_size

    return {
        "loss": total_loss / max(count, 1),
        "accuracy": correct / max(count, 1),
    }


def freqdebias_epoch(
    model,
    loader,
    optimizer,
    device,
    cfg,
    train=True,
    nacr_cfg=None,
    teacher_model=None,
    gradient_diagnostic=False,
):
    """
    FreqDebias training/evaluation with optional NACR and CP-NACR.

    Gradient diagnostic measures:
      - Original FreqDebias objective gradient
      - Real-image classification gradient
      - Synthetic-image classification gradient
      - CAM gradient
      - Attention gradient
      - Sphere classification gradient
      - Domain-vMF gradient
      - NACR and distillation gradient norms
      - Pairwise gradient cosine similarities

    Diagnostic mode processes one batch and does not update weights.
    """

    nacr_active = (
        train
        and nacr_cfg is not None
        and nacr_cfg.get("enabled", False)
    )

    cp_nacr_active = nacr_active and teacher_model is not None

    if gradient_diagnostic:
        if not train:
            raise ValueError(
                "Gradient diagnostics require train=True."
            )

        if not cp_nacr_active:
            raise ValueError(
                "Gradient diagnostics require CP-NACR with "
                "an enabled NACR configuration and teacher."
            )

    model.train(train)

    bn_frozen_layers = 0

    if cp_nacr_active:
        bn_frozen_layers = _freeze_batchnorm_running_stats(model)

        if bn_frozen_layers == 0:
            raise RuntimeError(
                "No BatchNorm layers found for CP-NACR."
            )

    if teacher_model is not None:
        teacher_model.eval()

        for parameter in teacher_model.parameters():
            parameter.requires_grad_(False)

    metric_names = [
        "total",
        "cls",
        "cam",
        "att",
        "sphere_cls",
        "sphere",
        "real_consistency",
    ]

    if nacr_active:
        metric_names.extend([
            "nacr_noisy_cls",
            "nacr_consistency",
            "nacr_corruption_batches",
        ])

    if cp_nacr_active:
        metric_names.extend([
            "cp_nacr_distillation",
            "cp_nacr_bn_frozen_layers",
        ])

    if gradient_diagnostic:
        metric_names.extend([
            "gradient_original_freqdebias",
            "gradient_noisy_classification",
            "gradient_noisy_consistency",
            "gradient_clean_distillation",
            "gradient_combined_total",
            "gradient_real_classification",
            "gradient_synthetic_classification",
            "gradient_cam",
            "gradient_attention",
            "gradient_sphere_classification",
            "gradient_domain_vmf",
            "diagnostic_synthetic_count",
            "cosine_original_noisy_cls",
            "cosine_original_consistency",
            "cosine_original_distillation",
            "cosine_noisy_cls_consistency",
        ])

    totals = {name: 0.0 for name in metric_names}
    count = 0

    context = torch.enable_grad() if train else torch.no_grad()

    with context:
        for batch in tqdm(loader, leave=False):
            images, view2, labels = _unpack_batch(batch, device)

            # 1. Student clean-image forward pass
            out1 = model(images, return_aux=True)

            if view2 is not None:
                out2 = model(view2, return_aux=True)

                real_cls_loss = _classification_pair_loss(
                    out1,
                    out2,
                    labels,
                )

                real_kl = kl_consistency(
                    out2["logits"],
                    out1["logits"],
                    cfg["tau"],
                )

                real_attention = attention_consistency(
                    out2["cams"],
                    out1["cams"],
                    labels,
                    cfg["tau"],
                )

                real_consistency = real_kl + real_attention

                real_cam_loss = 0.5 * (
                    F.cross_entropy(out1["cam_logits"], labels)
                    + F.cross_entropy(out2["cam_logits"], labels)
                )

                real_sphere_cls = 0.5 * (
                    F.cross_entropy(out1["sphere_logits"], labels)
                    + F.cross_entropy(out2["sphere_logits"], labels)
                )

                real_domain_loss = domain_vmf_consistency(
                    out1["features"],
                    out2["features"],
                )

            else:
                out2 = None

                real_cls_loss = F.cross_entropy(
                    out1["logits"],
                    labels,
                )

                real_consistency = real_cls_loss * 0.0

                real_cam_loss = F.cross_entropy(
                    out1["cam_logits"],
                    labels,
                )

                real_sphere_cls = F.cross_entropy(
                    out1["sphere_logits"],
                    labels,
                )

                real_domain_loss = real_cls_loss * 0.0

            # 2. Initialize synthetic losses as graph-connected zeros.
            synthetic_cls = real_cls_loss * 0.0
            synthetic_cam = real_cam_loss * 0.0
            synthetic_attention = real_consistency * 0.0
            synthetic_sphere_cls = real_sphere_cls * 0.0
            synthetic_domain_loss = real_domain_loss * 0.0

            # 3. Clean teacher distillation
            cp_nacr_distillation = real_cls_loss * 0.0

            if cp_nacr_active:
                with torch.no_grad():
                    teacher_out = teacher_model(
                        images,
                        return_aux=True,
                    )

                cp_nacr_distillation = _clean_distillation_loss(
                    teacher_out["logits"],
                    out1["logits"],
                    temperature=cfg.get("tau", 4.0),
                )

            # 4. NACR clean/noisy learning
            nacr_noisy_cls = real_cls_loss * 0.0
            nacr_consistency = real_cls_loss * 0.0
            nacr_corruption = None

            if nacr_active:
                noisy_images, nacr_corruption = _make_nacr_noisy_view(
                    images,
                    nacr_cfg,
                )

                if noisy_images is not None:
                    noisy_out = model(
                        noisy_images,
                        return_aux=True,
                    )

                    nacr_noisy_cls = F.cross_entropy(
                        noisy_out["logits"],
                        labels,
                    )

                    nacr_consistency = _nacr_prediction_consistency(
                        out1["logits"],
                        noisy_out["logits"],
                        temperature=cfg.get("tau", 4.0),
                    )

            # 5. Generate Fo-Mixup synthetic fake samples
            if train:
                from .fomixup import fo_mixup_batch

                synth, synth_labels, source_indices = fo_mixup_batch(
                    images,
                    labels,
                    model,
                    cfg,
                )

                if len(synth):
                    synth, synth_labels, source_indices = (
                        _confidence_filter(
                            synth,
                            synth_labels,
                            source_indices,
                            model,
                            cfg["confidence_lambda"],
                        )
                    )

                if cp_nacr_active:
                    _freeze_batchnorm_running_stats(model)

            else:
                synth = images.new_empty((0, *images.shape[1:]))
                synth_labels = labels.new_empty((0,))
                source_indices = labels.new_empty((0,))

            # 6. Synthetic-image losses
            if len(synth):
                synth_out = model(synth, return_aux=True)

                original_pair = {
                    key: value[source_indices]
                    for key, value in out1.items()
                }

                paired_labels = labels[source_indices]

                synthetic_cls = (
                    F.cross_entropy(out1["logits"], labels) * 0.0
                    + F.cross_entropy(
                        synth_out["logits"],
                        synth_labels,
                    )
                    + kl_consistency(
                        synth_out["logits"],
                        original_pair["logits"],
                        cfg["tau"],
                    )
                )

                synthetic_cam = F.cross_entropy(
                    synth_out["cam_logits"],
                    synth_labels,
                )

                synthetic_attention = attention_consistency(
                    synth_out["cams"],
                    original_pair["cams"],
                    paired_labels,
                    cfg["tau"],
                )

                synthetic_sphere_cls = F.cross_entropy(
                    synth_out["sphere_logits"],
                    synth_labels,
                )

                synthetic_domain_loss = domain_vmf_consistency(
                    original_pair["features"],
                    synth_out["features"],
                )

            cls_loss = real_cls_loss + synthetic_cls
            cam_loss = real_cam_loss + synthetic_cam
            att_loss = real_consistency + synthetic_attention
            sphere_cls = real_sphere_cls + synthetic_sphere_cls

            if len(synth):
                domain_loss = 0.5 * (
                    real_domain_loss + synthetic_domain_loss
                )
            else:
                domain_loss = real_domain_loss

            # 7. Original FreqDebias objective
            original_objective = (
                cls_loss
                + cfg["eta"] * cam_loss
                + cfg["delta"] * att_loss
                + cfg["mu"] * sphere_cls
                + cfg["rho"] * domain_loss
            )

            total_loss = original_objective

            # 8. Add NACR and CP-NACR objectives
            consistency_lambda = 0.0
            noisy_classification_lambda = 0.0
            clean_distillation_lambda = 0.0

            if nacr_active:
                consistency_lambda = float(
                    nacr_cfg.get("consistency_lambda", 0.5)
                )

                noisy_classification_lambda = float(
                    nacr_cfg.get("noisy_classification_lambda", 1.0)
                )

                clean_distillation_lambda = float(
                    nacr_cfg.get("clean_distillation_lambda", 0.0)
                )

                if consistency_lambda < 0:
                    raise ValueError(
                        "consistency_lambda cannot be negative."
                    )

                if noisy_classification_lambda < 0:
                    raise ValueError(
                        "noisy_classification_lambda cannot be negative."
                    )

                if clean_distillation_lambda < 0:
                    raise ValueError(
                        "clean_distillation_lambda cannot be negative."
                    )

                if (
                    clean_distillation_lambda > 0
                    and teacher_model is None
                ):
                    raise ValueError(
                        "A teacher_model is required when "
                        "clean_distillation_lambda is greater than zero."
                    )

                total_loss = (
                    original_objective
                    + consistency_lambda * nacr_consistency
                    + noisy_classification_lambda * nacr_noisy_cls
                    + clean_distillation_lambda * cp_nacr_distillation
                )

            # 9. Construct metrics
            values = {
                "total": total_loss,
                "cls": cls_loss,
                "cam": cam_loss,
                "att": att_loss,
                "sphere_cls": sphere_cls,
                "sphere": domain_loss,
                "real_consistency": real_consistency,
            }

            if nacr_active:
                values["nacr_noisy_cls"] = nacr_noisy_cls
                values["nacr_consistency"] = nacr_consistency

                values["nacr_corruption_batches"] = total_loss.new_tensor(
                    1.0 if nacr_corruption is not None else 0.0
                )

            if cp_nacr_active:
                values["cp_nacr_distillation"] = cp_nacr_distillation
                values["cp_nacr_bn_frozen_layers"] = (
                    total_loss.new_tensor(float(bn_frozen_layers))
                )

            # 10. Gradient diagnostics: one batch, no parameter updates
            if gradient_diagnostic:
                diagnostic_parameters = [
                    parameter
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ]

                if not diagnostic_parameters:
                    raise RuntimeError(
                        "No trainable student parameters found."
                    )

                # Component gradients from the original objective.
                real_cls_gradients = _calculate_gradients(
                    real_cls_loss,
                    diagnostic_parameters,
                )

                synthetic_cls_gradients = _calculate_gradients(
                    synthetic_cls,
                    diagnostic_parameters,
                )

                cam_gradients = _calculate_gradients(
                    cfg["eta"] * cam_loss,
                    diagnostic_parameters,
                )

                attention_gradients = _calculate_gradients(
                    cfg["delta"] * att_loss,
                    diagnostic_parameters,
                )

                sphere_gradients = _calculate_gradients(
                    cfg["mu"] * sphere_cls,
                    diagnostic_parameters,
                )

                domain_gradients = _calculate_gradients(
                    cfg["rho"] * domain_loss,
                    diagnostic_parameters,
                )

                # Gradients for the original and additional objectives.
                original_gradients = _calculate_gradients(
                    original_objective,
                    diagnostic_parameters,
                )

                noisy_cls_gradients = _calculate_gradients(
                    noisy_classification_lambda * nacr_noisy_cls,
                    diagnostic_parameters,
                )

                consistency_gradients = _calculate_gradients(
                    consistency_lambda * nacr_consistency,
                    diagnostic_parameters,
                )

                distillation_gradients = _calculate_gradients(
                    clean_distillation_lambda * cp_nacr_distillation,
                    diagnostic_parameters,
                )

                # Individual gradient norms.
                original_gradient_norm = _gradient_norm_from_values(
                    original_gradients
                )

                noisy_cls_gradient_norm = _gradient_norm_from_values(
                    noisy_cls_gradients
                )

                consistency_gradient_norm = _gradient_norm_from_values(
                    consistency_gradients
                )

                distillation_gradient_norm = _gradient_norm_from_values(
                    distillation_gradients
                )

                # Combined objective gradient norm.
                total_gradient_norm = _calculate_gradient_norm(
                    total_loss,
                    diagnostic_parameters,
                    retain_graph=False,
                )

                # Gradient cosine similarities.
                cosine_original_noisy_cls = _gradient_cosine_similarity(
                    original_gradients,
                    noisy_cls_gradients,
                )

                cosine_original_consistency = _gradient_cosine_similarity(
                    original_gradients,
                    consistency_gradients,
                )

                cosine_original_distillation = _gradient_cosine_similarity(
                    original_gradients,
                    distillation_gradients,
                )

                cosine_noisy_cls_consistency = _gradient_cosine_similarity(
                    noisy_cls_gradients,
                    consistency_gradients,
                )

                diagnostic_results = {
                    "gradient_original_freqdebias":
                        original_gradient_norm,

                    "gradient_noisy_classification":
                        noisy_cls_gradient_norm,

                    "gradient_noisy_consistency":
                        consistency_gradient_norm,

                    "gradient_clean_distillation":
                        distillation_gradient_norm,

                    "gradient_combined_total":
                        total_gradient_norm,

                    "gradient_real_classification":
                        _gradient_norm_from_values(real_cls_gradients),

                    "gradient_synthetic_classification":
                        _gradient_norm_from_values(synthetic_cls_gradients),

                    "gradient_cam":
                        _gradient_norm_from_values(cam_gradients),

                    "gradient_attention":
                        _gradient_norm_from_values(attention_gradients),

                    "gradient_sphere_classification":
                        _gradient_norm_from_values(sphere_gradients),

                    "gradient_domain_vmf":
                        _gradient_norm_from_values(domain_gradients),

                    "diagnostic_synthetic_count":
                        float(len(synth)),

                    "cosine_original_noisy_cls":
                        cosine_original_noisy_cls,

                    "cosine_original_consistency":
                        cosine_original_consistency,

                    "cosine_original_distillation":
                        cosine_original_distillation,

                    "cosine_noisy_cls_consistency":
                        cosine_noisy_cls_consistency,
                }

                values.update(diagnostic_results)

                batch_size = labels.size(0)

                for name, value in values.items():
                    totals[name] += (
                        float(value.detach())
                        if isinstance(value, torch.Tensor)
                        else float(value)
                    ) * batch_size

                count += batch_size

                # Do not call backward() or optimizer.step().
                break

            # 11. Normal optimization
            if train:
                if optimizer is None:
                    raise ValueError(
                        "An optimizer is required when train=True "
                        "and gradient_diagnostic=False."
                    )

                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()

                grad_clip = cfg.get("grad_clip", 5.0)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    grad_clip,
                )

                optimizer.step()

            # 12. Accumulate normal metrics
            batch_size = labels.size(0)

            for name, value in values.items():
                if name not in totals:
                    continue

                metric_value = (
                    float(value.detach())
                    if isinstance(value, torch.Tensor)
                    else float(value)
                )

                totals[name] += metric_value * batch_size

            count += batch_size

    return {
        name: value / max(count, 1)
        for name, value in totals.items()
    }
