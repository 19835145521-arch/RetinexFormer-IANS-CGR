# STAGE36: copy-only, opt-in research extension; do not edit frozen models.
# Based on user-supplied RetinexFormer_IANS_SoftCGR_arch.py.
# -*- coding: utf-8 -*-
"""
RetinexFormer + IANS-v2 + unified Soft Conditional Gradient Routing (Soft-CGR)

Place this file at:
D:\Project\Retinexformer\basicsr\models\archs\
RetinexFormer_IANS_Ablation_arch.py

Design:
    routed(x, alpha) = x + alpha * (x.detach() - x)

Forward value:
    routed(x, alpha) == x

Backward derivative:
    d routed / d x = 1 - alpha

Therefore:
    alpha = 0.00 -> No-CGR
    alpha = 1.00 -> hard CGR
    0 < alpha < 1 -> partial conditional-gradient retention

The final enhanced-image path remains live. Routing is applied only to selected
conditioning uses of enhanced_img, low_img, illu_fea and illu_map. IANS and the
main restoration path remain trainable.

This architecture adds no trainable parameters and no persistent buffers, so
its state-dict keys and tensor shapes remain compatible with IANS-v2/CGR-All.
"""

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.models.archs.RetinexFormer_arch import (
    Denoiser,
    Illumination_Estimator,
)
from basicsr.models.archs.RetinexFormer_IANS_v2_arch import (
    ReliabilityStructureAwareNoiseSuppression,
)


def _validate_alpha(value, name="alpha"):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("{} must be finite.".format(name))
    if value < 0.0 or value > 1.0:
        raise ValueError("{} must be in [0, 1], got {}.".format(name, value))
    return value


def soft_cgr_route(tensor, alpha):
    """Identity-valued gradient router.

    The subtraction is exactly zero in the forward pass because both operands
    contain the same values. The detach changes only the backward derivative.
    """
    alpha = _validate_alpha(alpha)
    if alpha <= 0.0:
        return tensor
    if alpha >= 1.0:
        return tensor.detach()
    return tensor + alpha * (tensor.detach() - tensor)


class AblationSchedule(object):
    """Iteration-based scalar alpha schedule.

    Supported modes:
        constant:
            alpha = alpha_start for all iterations.

        linear:
            alpha_start before/start_iter, linear interpolation inside the
            interval, and alpha_end after/end_iter.

        cosine:
            same endpoints as linear, using a half-cosine interpolation.
    """

    VALID_MODES = ("constant", "linear", "cosine")

    def __init__(
        self,
        mode="constant",
        alpha_start=1.0,
        alpha_end=None,
        start_iter=0,
        end_iter=0,
    ):
        mode = str(mode).strip().lower()
        if mode not in self.VALID_MODES:
            raise ValueError(
                "Unsupported cgr_mode '{}'; valid modes are {}.".format(
                    mode,
                    self.VALID_MODES,
                )
            )

        alpha_start = _validate_alpha(alpha_start, "alpha_start")
        if alpha_end is None:
            alpha_end = alpha_start
        alpha_end = _validate_alpha(alpha_end, "alpha_end")

        start_iter = int(start_iter)
        end_iter = int(end_iter)
        if start_iter < 0 or end_iter < 0:
            raise ValueError("start_iter and end_iter must be non-negative.")
        if mode != "constant" and end_iter <= start_iter:
            raise ValueError(
                "{} schedule requires end_iter > start_iter.".format(mode)
            )

        self.mode = mode
        self.alpha_start = alpha_start
        self.alpha_end = alpha_end
        self.start_iter = start_iter
        self.end_iter = end_iter

    def alpha_at(self, current_iter):
        current_iter = int(current_iter)

        if self.mode == "constant":
            return self.alpha_start

        if current_iter <= self.start_iter:
            return self.alpha_start
        if current_iter >= self.end_iter:
            return self.alpha_end

        progress = (
            float(current_iter - self.start_iter)
            / float(self.end_iter - self.start_iter)
        )

        if self.mode == "linear":
            weight = progress
        elif self.mode == "cosine":
            weight = 0.5 - 0.5 * math.cos(math.pi * progress)
        else:
            raise RuntimeError("Unexpected schedule mode: {}".format(self.mode))

        return (
            self.alpha_start
            + (self.alpha_end - self.alpha_start) * weight
        )

    def as_dict(self):
        return {
            "mode": self.mode,
            "alpha_start": self.alpha_start,
            "alpha_end": self.alpha_end,
            "start_iter": self.start_iter,
            "end_iter": self.end_iter,
        }


class ReliabilityStructureAwareNoiseSuppressionAblation(
    ReliabilityStructureAwareNoiseSuppression
):
    """IANS-v2 whose conditioning inputs use unified Soft-CGR."""

    def __init__(self, *args, **kwargs):
        self.use_reliability = bool(kwargs.pop("use_reliability", True))
        self.use_structure = bool(kwargs.pop("use_structure", True))
        self.route_illu_fea = bool(kwargs.pop("route_illu_fea", True))
        self.route_illu_map = bool(kwargs.pop("route_illu_map", True))
        super(
            ReliabilityStructureAwareNoiseSuppressionAblation,
            self,
        ).__init__(*args, **kwargs)

        self.cgr_alpha = 1.0
        self.route_enhanced = True
        self.route_illumination = True
        self.route_low = True

    def set_cgr_state(
        self,
        alpha,
        route_enhanced=True,
        route_illumination=True,
        route_low=True,
    ):
        self.cgr_alpha = _validate_alpha(alpha)
        self.route_enhanced = bool(route_enhanced)
        self.route_illumination = bool(route_illumination)
        self.route_low = bool(route_low)

    def _route(self, tensor, enabled):
        return soft_cgr_route(
            tensor,
            self.cgr_alpha if enabled else 0.0,
        )

    def forward(
        self,
        enhanced_img,
        low_img,
        illu_fea,
        illu_map,
    ):
        if enhanced_img.ndim != 4:
            raise ValueError("enhanced_img must be BCHW.")
        if low_img.ndim != 4:
            raise ValueError("low_img must be BCHW.")
        if illu_fea.ndim != 4:
            raise ValueError("illu_fea must be BCHW.")
        if illu_map.ndim != 4:
            raise ValueError("illu_map must be BCHW.")

        if enhanced_img.shape[1] != 3:
            raise ValueError("enhanced_img must have three channels.")
        if low_img.shape[1] != 3:
            raise ValueError("low_img must have three channels.")
        if illu_map.shape[1] != 3:
            raise ValueError("illu_map must have three channels.")

        if enhanced_img.shape[-2:] != low_img.shape[-2:]:
            raise ValueError("enhanced_img/low_img spatial mismatch.")
        if enhanced_img.shape[-2:] != illu_fea.shape[-2:]:
            raise ValueError("enhanced_img/illu_fea spatial mismatch.")
        if enhanced_img.shape[-2:] != illu_map.shape[-2:]:
            raise ValueError("enhanced_img/illu_map spatial mismatch.")

        # Only conditioning copies are routed. The final enhanced image remains
        # live in the output expression below.
        enhanced_cond = self._route(
            enhanced_img,
            self.route_enhanced,
        )
        low_cond = self._route(
            low_img,
            self.route_low,
        )
        illu_fea_cond = self._route(
            illu_fea,
            self.route_illumination and self.route_illu_fea,
        )
        illu_map_cond = self._route(
            illu_map,
            self.route_illumination and self.route_illu_map,
        )

        pad = self.pool_size // 2

        local_mean = F.avg_pool2d(
            enhanced_cond,
            kernel_size=self.pool_size,
            stride=1,
            padding=pad,
            count_include_pad=False,
        )
        high_residual = enhanced_cond - local_mean

        image_feature = self.image_encoder(
            torch.cat(
                [enhanced_cond, high_residual],
                dim=1,
            )
        )
        illumination_feature = self.illumination_encoder(
            illu_fea_cond
        )

        noise_feature = self.noise_fusion(
            torch.cat(
                [image_feature, illumination_feature],
                dim=1,
            )
        )
        predicted_noise = self.noise_out(noise_feature)

        darkness_prior = (
            1.0 - low_cond.mean(dim=1, keepdim=True)
        ).clamp(0.0, 1.0)

        gain_prior = torch.tanh(
            illu_map_cond.abs().mean(
                dim=1,
                keepdim=True,
            )
        )

        learned_gate = self.gate(
            torch.cat(
                [
                    illu_fea_cond,
                    darkness_prior,
                    gain_prior,
                ],
                dim=1,
            )
        )

        noise_confidence, local_signal = (
            self._local_noise_reliability(
                enhanced_cond
            )
        )

        structure_protection = self._structure_protection(
            enhanced_cond,
            local_signal,
        )
        # Keep all trainable weights and forward branch dimensions unchanged.
        if not self.use_reliability:
            noise_confidence = torch.ones_like(noise_confidence)
        if not self.use_structure:
            structure_protection = torch.ones_like(structure_protection)

        safe_gate = (
            learned_gate
            * darkness_prior
            * noise_confidence
            * structure_protection
        )

        bounded_noise = self.noise_bound * torch.tanh(
            predicted_noise / self.noise_bound
        )

        # IMPORTANT: the base enhanced_img is live. Soft-CGR only controls
        # conditional feedback, not the main image/output gradient path.
        output = (
            enhanced_img
            - self.current_scale()
            * safe_gate
            * bounded_noise
        )

        return output


class RetinexFormer_IANS_Ablation_Single_Stage(nn.Module):
    """One RetinexFormer stage with IANS-v2 and Soft-CGR."""

    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        n_feat=31,
        level=2,
        num_blocks=(1, 1, 1),
        ians_hidden_channels=16,
        ians_max_scale=0.20,
        ians_init_scale=0.10,
        ians_pool_size=3,
        ians_reliability_pool_size=5,
        ians_noise_bound=0.20,
        cgr_route_enhanced=True,
        cgr_route_illumination=True,
        cgr_route_low=True,
        cgr_route_denoiser_illumination=True,
        ians_use_reliability=True,
        ians_use_structure=True,
        cgr_route_illu_fea=True,
        cgr_route_illu_map=True,
    ):
        super(
            RetinexFormer_IANS_Ablation_Single_Stage,
            self,
        ).__init__()

        # Construction order matches IANS-v2:
        # estimator -> denoiser -> IANS.
        self.estimator = Illumination_Estimator(n_feat)

        self.denoiser = Denoiser(
            in_dim=in_channels,
            out_dim=out_channels,
            dim=n_feat,
            level=level,
            num_blocks=list(num_blocks),
        )

        self.ians = (
            ReliabilityStructureAwareNoiseSuppressionAblation(
                illu_channels=n_feat,
                hidden_channels=ians_hidden_channels,
                max_scale=ians_max_scale,
                init_scale=ians_init_scale,
                pool_size=ians_pool_size,
                reliability_pool_size=(
                    ians_reliability_pool_size
                ),
                noise_bound=ians_noise_bound,
                use_reliability=ians_use_reliability,
                use_structure=ians_use_structure,
                route_illu_fea=cgr_route_illu_fea,
                route_illu_map=cgr_route_illu_map,
            )
        )

        self.cgr_alpha = 1.0
        self.cgr_route_enhanced = bool(
            cgr_route_enhanced
        )
        self.cgr_route_illumination = bool(
            cgr_route_illumination
        )
        self.cgr_route_low = bool(cgr_route_low)
        self.cgr_route_denoiser_illumination = bool(
            cgr_route_denoiser_illumination
        )

        self.set_cgr_alpha(self.cgr_alpha)

    def set_cgr_route_flags(
        self,
        route_enhanced,
        route_illumination,
        route_low,
        route_denoiser_illumination,
    ):
        self.cgr_route_enhanced = bool(route_enhanced)
        self.cgr_route_illumination = bool(
            route_illumination
        )
        self.cgr_route_low = bool(route_low)
        self.cgr_route_denoiser_illumination = bool(
            route_denoiser_illumination
        )
        self.set_cgr_alpha(self.cgr_alpha)

    def set_cgr_alpha(self, alpha):
        self.cgr_alpha = _validate_alpha(alpha)
        self.ians.set_cgr_state(
            alpha=self.cgr_alpha,
            route_enhanced=self.cgr_route_enhanced,
            route_illumination=(
                self.cgr_route_illumination
            ),
            route_low=self.cgr_route_low,
        )

    def get_cgr_state(self):
        return {
            "alpha": self.cgr_alpha,
            "route_enhanced": (
                self.cgr_route_enhanced
            ),
            "route_illumination": (
                self.cgr_route_illumination
            ),
            "route_low": self.cgr_route_low,
            "route_denoiser_illumination": (
                self.cgr_route_denoiser_illumination
            ),
        }

    def forward(self, img):
        illu_fea, illu_map = self.estimator(img)

        # Main Retinex enhancement path stays live.
        enhanced_img = img * illu_map + img

        suppressed_img = self.ians(
            enhanced_img=enhanced_img,
            low_img=img,
            illu_fea=illu_fea,
            illu_map=illu_map,
        )

        denoiser_illu = soft_cgr_route(
            illu_fea,
            (
                self.cgr_alpha
                if self.cgr_route_denoiser_illumination
                else 0.0
            ),
        )

        return self.denoiser(
            suppressed_img,
            denoiser_illu,
        )


class RetinexFormer_IANS_Ablation(nn.Module):
    """YAML type: RetinexFormer_IANS_Ablation."""

    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        n_feat=31,
        stage=3,
        num_blocks=(1, 1, 1),
        ians_hidden_channels=16,
        ians_max_scale=0.20,
        ians_init_scale=0.10,
        ians_pool_size=3,
        ians_reliability_pool_size=5,
        ians_noise_bound=0.20,
        cgr_mode="constant",
        cgr_alpha_start=1.0,
        cgr_alpha_end=None,
        cgr_start_iter=0,
        cgr_end_iter=0,
        cgr_route_enhanced=True,
        cgr_route_illumination=True,
        cgr_route_low=True,
        cgr_route_denoiser_illumination=True,
        ians_use_reliability=True,
        ians_use_structure=True,
        cgr_route_illu_fea=True,
        cgr_route_illu_map=True,
    ):
        super(
            RetinexFormer_IANS_Ablation,
            self,
        ).__init__()

        self.stage = int(stage)
        self.ablation_config = dict(
            ians_use_reliability=bool(ians_use_reliability),
            ians_use_structure=bool(ians_use_structure),
            cgr_route_illu_fea=bool(cgr_route_illu_fea),
            cgr_route_illu_map=bool(cgr_route_illu_map),
        )

        self.cgr_schedule = AblationSchedule(
            mode=cgr_mode,
            alpha_start=cgr_alpha_start,
            alpha_end=cgr_alpha_end,
            start_iter=cgr_start_iter,
            end_iter=cgr_end_iter,
        )

        self.cgr_route_enhanced = bool(
            cgr_route_enhanced
        )
        self.cgr_route_illumination = bool(
            cgr_route_illumination
        )
        self.cgr_route_low = bool(cgr_route_low)
        self.cgr_route_denoiser_illumination = bool(
            cgr_route_denoiser_illumination
        )

        self.body = nn.Sequential(
            *[
                RetinexFormer_IANS_Ablation_Single_Stage(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    n_feat=n_feat,
                    level=2,
                    num_blocks=list(num_blocks),
                    ians_hidden_channels=(
                        ians_hidden_channels
                    ),
                    ians_max_scale=ians_max_scale,
                    ians_init_scale=ians_init_scale,
                    ians_pool_size=ians_pool_size,
                    ians_reliability_pool_size=(
                        ians_reliability_pool_size
                    ),
                    ians_noise_bound=ians_noise_bound,
                    cgr_route_enhanced=(
                        self.cgr_route_enhanced
                    ),
                    cgr_route_illumination=(
                        self.cgr_route_illumination
                    ),
                    cgr_route_low=self.cgr_route_low,
                    cgr_route_denoiser_illumination=(
                        self.cgr_route_denoiser_illumination
                    ),
                    ians_use_reliability=ians_use_reliability,
                    ians_use_structure=ians_use_structure,
                    cgr_route_illu_fea=cgr_route_illu_fea,
                    cgr_route_illu_map=cgr_route_illu_map,
                )
                for _ in range(self.stage)
            ]
        )

        self.current_cgr_iteration = 0
        self.current_cgr_alpha = (
            self.cgr_schedule.alpha_at(0)
        )
        self.set_cgr_iteration(0)

    def set_cgr_route_flags(
        self,
        route_enhanced,
        route_illumination,
        route_low,
        route_denoiser_illumination,
    ):
        self.cgr_route_enhanced = bool(route_enhanced)
        self.cgr_route_illumination = bool(
            route_illumination
        )
        self.cgr_route_low = bool(route_low)
        self.cgr_route_denoiser_illumination = bool(
            route_denoiser_illumination
        )

        for stage_module in self.body:
            stage_module.set_cgr_route_flags(
                route_enhanced=(
                    self.cgr_route_enhanced
                ),
                route_illumination=(
                    self.cgr_route_illumination
                ),
                route_low=self.cgr_route_low,
                route_denoiser_illumination=(
                    self.cgr_route_denoiser_illumination
                ),
            )

    def set_cgr_alpha(self, alpha):
        self.current_cgr_alpha = _validate_alpha(
            alpha
        )
        for stage_module in self.body:
            stage_module.set_cgr_alpha(
                self.current_cgr_alpha
            )

    def set_cgr_iteration(self, current_iter):
        self.current_cgr_iteration = int(current_iter)
        alpha = self.cgr_schedule.alpha_at(
            self.current_cgr_iteration
        )
        self.set_cgr_alpha(alpha)
        return self.current_cgr_alpha

    def get_cgr_state(self) -> Dict[str, object]:
        return {
            "iteration": self.current_cgr_iteration,
            "alpha": self.current_cgr_alpha,
            "schedule": self.cgr_schedule.as_dict(),
            "route_enhanced": (
                self.cgr_route_enhanced
            ),
            "route_illumination": (
                self.cgr_route_illumination
            ),
            "route_low": self.cgr_route_low,
            "route_denoiser_illumination": (
                self.cgr_route_denoiser_illumination
            ),
            "ablation_config": self.ablation_config,
            "stage_states": [
                stage_module.get_cgr_state()
                for stage_module in self.body
            ],
        }

    def forward(self, x):
        return self.body(x)
