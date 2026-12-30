
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet34, ResNet34_Weights


class AlignmentBlock(nn.Module):
    """Align multi-stage ResNet feature maps to a common dimension."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.res = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.proj(x)
        return self.act(x + self.res(x))


class VMFClassifier(nn.Module):
    """
    Class-conditional von Mises-Fisher classifier.

    This module classifies features into real/fake classes.
    It is kept separate from the domain-level vMF consistency
    calculation, which will be implemented in losses.py.
    """

    def __init__(self, dim, num_classes=2):
        super().__init__()

        self.dim = dim
        self.num_classes = num_classes

        self.mu = nn.Parameter(torch.randn(num_classes, dim))
        self.raw_kappa = nn.Parameter(torch.ones(num_classes) * 2.0)

        self.register_buffer(
            "class_prior",
            torch.ones(num_classes) / num_classes
        )

        self.bessel_terms = 512

    def parameters_vmf(self):
        mu = F.normalize(self.mu, dim=1)
        kappa = F.softplus(self.raw_kappa) + 1e-4
        return mu, kappa

    def log_bessel_i(self, nu, x):
        """Stable log-domain modified Bessel function calculation."""

        dtype = x.dtype
        x64 = x.double().clamp_min(1e-12)

        nu64 = torch.as_tensor(
            nu, dtype=torch.float64, device=x.device
        )

        m = torch.arange(
            self.bessel_terms,
            dtype=torch.float64,
            device=x.device
        )

        log_half_x = torch.log(x64 / 2.0)

        log_terms = (
            2.0 * log_half_x.unsqueeze(-1) * m
            - torch.lgamma(m + 1.0)
            - torch.lgamma(m + nu64 + 1.0)
            + torch.lgamma(nu64 + 1.0)
        )

        result = (
            nu64 * log_half_x
            - torch.lgamma(nu64 + 1.0)
            + torch.logsumexp(log_terms, dim=-1)
        )

        return result.to(dtype)

    def log_normalizer(self, kappa):
        nu = self.dim / 2.0 - 1.0

        log_i = self.log_bessel_i(nu, kappa)

        return (
            nu * torch.log(kappa)
            - (self.dim / 2.0) * math.log(2.0 * math.pi)
            - log_i
        )

    def forward(self, z):
        z = F.normalize(z, dim=1)

        mu, kappa = self.parameters_vmf()

        dot = z @ mu.t()

        logp = (
            self.log_normalizer(kappa)[None, :]
            + kappa[None, :] * dot
        )

        prior = torch.log(
            self.class_prior.clamp_min(1e-8)
        )[None, :]

        return logp + prior


class CAMRefinement(nn.Module):
    """
    Refine class activation maps using a class-wise highlighted region
    and learnable instance normalization.

    This is an explicit implementation choice for the CAM refinement
    described in the paper; it should not be treated as a claim that
    every detail of the authors' unpublished implementation is known.
    """

    def __init__(self, num_classes=2, eps=1e-5):
        super().__init__()

        self.num_classes = num_classes
        self.eps = eps

        self.gamma = nn.Parameter(torch.ones(1, num_classes, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, num_classes, 1, 1))

    def forward(self, cams):
        # Normalize each CAM spatially.
        mean = cams.mean(dim=(-2, -1), keepdim=True)
        var = cams.var(
            dim=(-2, -1),
            keepdim=True,
            unbiased=False
        )

        normalized = (cams - mean) / torch.sqrt(var + self.eps)

        # Class-wise highlighted regions.
        positive = F.relu(cams)

        threshold = positive.mean(
            dim=(-2, -1),
            keepdim=True
        )

        mask = (positive >= threshold).to(cams.dtype)

        refined = normalized * mask

        refined = (
            refined * self.gamma
            + self.beta
        )

        return refined


class FreqDebiasNet(nn.Module):

    def __init__(
        self,
        pretrained=False,
        vmf_dim=256,
        imagenet_weights_path=None
    ):
        super().__init__()

        base = resnet34(weights=None)

        if pretrained:

            if imagenet_weights_path:

                state = torch.load(
                    imagenet_weights_path,
                    map_location="cpu",
                    weights_only=True
                )

                base.load_state_dict(state, strict=True)

            else:

                base = resnet34(
                    weights=ResNet34_Weights.IMAGENET1K_V1
                )

        self.stem = nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool
        )

        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        self.backbone_dim = 512

        self.classifier = nn.Linear(512, 2)

        self.align1 = AlignmentBlock(64, vmf_dim)
        self.align2 = AlignmentBlock(128, vmf_dim)
        self.align3 = AlignmentBlock(256, vmf_dim)
        self.align4 = AlignmentBlock(512, vmf_dim)

        self.fuse = nn.Sequential(
            nn.Conv2d(
                vmf_dim * 4,
                vmf_dim,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(vmf_dim),
            nn.ReLU(inplace=True)
        )

        self.vmf = VMFClassifier(vmf_dim, num_classes=2)

        self.cam_classifier = nn.Linear(
            512,
            2,
            bias=False
        )

        self.cam_refinement = CAMRefinement(num_classes=2)

    def forward_features(self, x):

        x = self.stem(x)

        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)

        return f1, f2, f3, f4

    def forward(self, x, return_aux=False):

        f1, f2, f3, f4 = self.forward_features(x)

        pooled = F.adaptive_avg_pool2d(
            f4, 1
        ).flatten(1)

        logits = self.classifier(pooled)

        if not return_aux:
            return logits

        target_size = f4.shape[-2:]

        aligned = []

        for feat, block in zip(
            (f1, f2, f3, f4),
            (
                self.align1,
                self.align2,
                self.align3,
                self.align4
            )
        ):

            a = block(feat)

            a = F.adaptive_avg_pool2d(
                a,
                target_size
            )

            aligned.append(a)

        fused = self.fuse(
            torch.cat(aligned, dim=1)
        )

        global_vec = F.adaptive_avg_pool2d(
            fused, 1
        ).flatten(1)

        sphere_logits = self.vmf(global_vec)

        cam_logits = self.cam_classifier(pooled)

        cams = torch.einsum(
            "nc,bchw->bnhw",
            self.cam_classifier.weight,
            f4
        )

        refined_cams = self.cam_refinement(cams)

        return {
            "logits": logits,
            "features": global_vec,
            "sphere_logits": sphere_logits,
            "cam_logits": cam_logits,
            "cams": cams,
            "refined_cams": refined_cams,
        }
