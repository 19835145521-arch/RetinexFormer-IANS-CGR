# -*- coding: utf-8 -*-
"""
RetinexFormer + IANS-v3-GI
Reliability- and Structure-Aware Illumination-Aware Noise Suppression

IANS-v2 is a new branch derived from frozen IANS-v1. It keeps the v1 noise
predictor, illumination gate, zero-initialized residual projection and bounded
global scale, while adding three parameter-free safety mechanisms:

1. Local-SNR noise reliability: suppress more only where local fluctuation is
   large relative to local signal strength.
2. Relative-gradient structure protection: reduce suppression around strong
   edges/textures.
3. Bounded noise residual: tanh bounds the predicted residual magnitude before
   subtraction, reducing seed/distribution sensitivity.

The final noise projection remains zero-initialized, so the initial network is
strictly equivalent to the original RetinexFormer (up to exact parameter copy).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.models.archs.RetinexFormer_arch import (
    Denoiser,
    Illumination_Estimator,
)


class GradientIsolatedReliabilityStructureAwareNoiseSuppression(nn.Module):
    """IANS-v2 noise suppression module.

    Args:
        illu_channels (int): illumination feature channels.
        hidden_channels (int): internal channels; identical to IANS-v1.
        max_scale (float): upper bound of global suppression scale.
        init_scale (float): initial global suppression scale.
        pool_size (int): local high-frequency residual pooling size (v1 path).
        reliability_pool_size (int): local statistics window for SNR reliability.
        noise_bound (float): absolute bound of per-channel predicted noise after tanh.
        eps (float): numerical stability constant for parameter-free priors.
    """

    def __init__(
        self,
        illu_channels=40,
        hidden_channels=16,
        max_scale=0.20,
        init_scale=0.10,
        pool_size=3,
        reliability_pool_size=5,
        noise_bound=0.20,
        eps=1e-6,
    ):
        super(GradientIsolatedReliabilityStructureAwareNoiseSuppression, self).__init__()

        if illu_channels <= 0:
            raise ValueError("illu_channels 必须大于 0。")
        if hidden_channels <= 0:
            raise ValueError("hidden_channels 必须大于 0。")
        if max_scale <= 0:
            raise ValueError("max_scale 必须大于 0。")
        if not (0 < init_scale < max_scale):
            raise ValueError("init_scale 必须满足 0 < init_scale < max_scale。")
        if pool_size <= 0 or pool_size % 2 == 0:
            raise ValueError("pool_size 必须为正奇数。")
        if reliability_pool_size <= 0 or reliability_pool_size % 2 == 0:
            raise ValueError("reliability_pool_size 必须为正奇数。")
        if noise_bound <= 0:
            raise ValueError("noise_bound 必须大于 0。")
        if eps <= 0:
            raise ValueError("eps 必须大于 0。")

        self.pool_size = int(pool_size)
        self.reliability_pool_size = int(reliability_pool_size)
        self.max_scale = float(max_scale)
        self.noise_bound = float(noise_bound)
        self.eps = float(eps)

        # ------------------------------------------------------------------
        # IANS-v1 trainable path: intentionally kept unchanged.
        # ------------------------------------------------------------------
        self.image_encoder = nn.Sequential(
            nn.Conv2d(
                6,
                hidden_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=True,
            ),
            nn.GELU(),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=hidden_channels,
                bias=False,
            ),
            nn.GELU(),
        )

        self.illumination_encoder = nn.Sequential(
            nn.Conv2d(
                illu_channels,
                hidden_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True,
            ),
            nn.GELU(),
        )

        self.noise_fusion = nn.Sequential(
            nn.Conv2d(
                hidden_channels * 2,
                hidden_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
            ),
            nn.GELU(),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=hidden_channels,
                bias=False,
            ),
            nn.GELU(),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
            ),
            nn.GELU(),
        )

        self.noise_out = nn.Conv2d(
            hidden_channels,
            3,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        nn.init.zeros_(self.noise_out.weight)

        self.gate = nn.Sequential(
            nn.Conv2d(
                illu_channels + 2,
                hidden_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True,
            ),
            nn.GELU(),
            nn.Conv2d(
                hidden_channels,
                3,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True,
            ),
            nn.Sigmoid(),
        )

        ratio = float(init_scale) / float(max_scale)
        initial_logit = math.log(ratio / (1.0 - ratio))
        self.scale_logit = nn.Parameter(
            torch.tensor(initial_logit, dtype=torch.float32)
        )

    def current_scale(self):
        """Return the bounded global suppression scale."""
        return self.max_scale * torch.sigmoid(self.scale_logit)

    def _local_noise_reliability(self, enhanced_img):
        """Parameter-free low-SNR noise confidence in [0, 1].

        We use a stable equivalent of 1 / (1 + SNR):

            confidence = sigma / (|mu| + sigma + eps)

        where mu and sigma are local luminance mean and standard deviation.
        High local signal / low fluctuation -> small confidence.
        Low local signal / high fluctuation -> large confidence.
        """
        luminance = enhanced_img.mean(dim=1, keepdim=True)
        pad = self.reliability_pool_size // 2

        local_mean = F.avg_pool2d(
            luminance,
            kernel_size=self.reliability_pool_size,
            stride=1,
            padding=pad,
            count_include_pad=False,
        )

        local_second = F.avg_pool2d(
            luminance * luminance,
            kernel_size=self.reliability_pool_size,
            stride=1,
            padding=pad,
            count_include_pad=False,
        )

        local_var = (
            local_second - local_mean * local_mean
        ).clamp_min(0.0)

        local_std = torch.sqrt(local_var + self.eps)
        signal = local_mean.abs()

        noise_confidence = local_std / (
            signal + local_std + self.eps
        )

        return noise_confidence.clamp(0.0, 1.0), signal

    def _structure_protection(self, enhanced_img, local_signal):
        """Parameter-free structure protection factor in [0, 1].

        Strong relative gradients produce a smaller factor, so IANS-v2 reduces
        subtraction around edges/textures. Flat regions remain near 1.
        """
        luminance = enhanced_img.mean(dim=1, keepdim=True)

        grad_x = torch.abs(
            luminance[:, :, :, 1:] - luminance[:, :, :, :-1]
        )
        # Deterministic equivalent of replicate-padding the last column.
        # Avoid F.pad(..., mode="replicate"), whose CUDA backward is
        # nondeterministic in the locked PyTorch environment.
        grad_x = torch.cat(
            [
                grad_x,
                grad_x[:, :, :, -1:],
            ],
            dim=3,
        )

        grad_y = torch.abs(
            luminance[:, :, 1:, :] - luminance[:, :, :-1, :]
        )
        # Deterministic equivalent of replicate-padding the last row.
        grad_y = torch.cat(
            [
                grad_y,
                grad_y[:, :, -1:, :],
            ],
            dim=2,
        )

        gradient = grad_x + grad_y
        relative_gradient = gradient / (
            local_signal + self.eps
        )

        protection = 1.0 / (1.0 + relative_gradient)
        return protection.clamp(0.0, 1.0)

    def forward(
        self,
        enhanced_img,
        low_img,
        illu_fea,
        illu_map,
    ):
        if enhanced_img.ndim != 4:
            raise ValueError("enhanced_img 必须是 BCHW 四维张量。")
        if low_img.ndim != 4:
            raise ValueError("low_img 必须是 BCHW 四维张量。")
        if illu_fea.ndim != 4:
            raise ValueError("illu_fea 必须是 BCHW 四维张量。")
        if illu_map.ndim != 4:
            raise ValueError("illu_map 必须是 BCHW 四维张量。")

        if enhanced_img.shape[1] != 3:
            raise ValueError("enhanced_img 必须为三通道图像。")
        if low_img.shape[1] != 3:
            raise ValueError("low_img 必须为三通道图像。")
        if illu_map.shape[1] != 3:
            raise ValueError("illu_map 必须为三通道张量。")

        if enhanced_img.shape[-2:] != low_img.shape[-2:]:
            raise ValueError("enhanced_img 与 low_img 的空间尺寸必须一致。")
        if enhanced_img.shape[-2:] != illu_fea.shape[-2:]:
            raise ValueError("enhanced_img 与 illu_fea 的空间尺寸必须一致。")
        if enhanced_img.shape[-2:] != illu_map.shape[-2:]:
            raise ValueError("enhanced_img 与 illu_map 的空间尺寸必须一致。")

        # ------------------------------------------------------------------
        # IANS-v3-GI:
        # Forward values are unchanged, but the IANS conditioning branch
        # cannot backpropagate into the RetinexFormer illumination estimator.
        #
        # IMPORTANT:
        # output still uses the live enhanced_img below, so the original
        # backbone path remains differentiable.
        # ------------------------------------------------------------------
        enhanced_cond = enhanced_img.detach()
        low_cond = low_img.detach()
        illu_fea_cond = illu_fea.detach()
        illu_map_cond = illu_map.detach()


        # ------------------------------------------------------------------
        # IANS-v1 predictor path.
        # ------------------------------------------------------------------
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
            torch.cat([enhanced_cond, high_residual], dim=1)
        )
        illumination_feature = self.illumination_encoder(illu_fea_cond)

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
            illu_map_cond.abs().mean(dim=1, keepdim=True)
        )

        learned_gate = self.gate(
            torch.cat(
                [illu_fea_cond, darkness_prior, gain_prior],
                dim=1,
            )
        )

        # ------------------------------------------------------------------
        # IANS-v2 parameter-free safety factors.
        # ------------------------------------------------------------------
        noise_confidence, local_signal = self._local_noise_reliability(
            enhanced_cond
        )

        structure_protection = self._structure_protection(
            enhanced_cond,
            local_signal,
        )

        # 1-channel parameter-free factors broadcast to RGB gate.
        safe_gate = (
            learned_gate
            * darkness_prior
            * noise_confidence
            * structure_protection
        )

        # Bound the predicted residual itself, independent from the bounded
        # global scale. This limits extreme seed/distribution-specific updates.
        bounded_noise = self.noise_bound * torch.tanh(
            predicted_noise / self.noise_bound
        )

        output = (
            enhanced_img
            - self.current_scale()
            * safe_gate
            * bounded_noise
        )

        return output


class RetinexFormer_IANS_v3_GI_Single_Stage(nn.Module):
    """RetinexFormer single stage + IANS-v2."""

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
    ):
        super(RetinexFormer_IANS_v3_GI_Single_Stage, self).__init__()

        # Keep baseline construction order unchanged: estimator -> denoiser.
        # IANS is constructed last so extra random initialization does not alter
        # common baseline parameter initialization under the same seed.
        self.estimator = Illumination_Estimator(n_feat)

        self.denoiser = Denoiser(
            in_dim=in_channels,
            out_dim=out_channels,
            dim=n_feat,
            level=level,
            num_blocks=list(num_blocks),
        )

        self.ians = GradientIsolatedReliabilityStructureAwareNoiseSuppression(
            illu_channels=n_feat,
            hidden_channels=ians_hidden_channels,
            max_scale=ians_max_scale,
            init_scale=ians_init_scale,
            pool_size=ians_pool_size,
            reliability_pool_size=ians_reliability_pool_size,
            noise_bound=ians_noise_bound,
        )

    def forward(self, img):
        illu_fea, illu_map = self.estimator(img)
        enhanced_img = img * illu_map + img

        suppressed_img = self.ians(
            enhanced_img=enhanced_img,
            low_img=img,
            illu_fea=illu_fea,
            illu_map=illu_map,
        )

        return self.denoiser(suppressed_img, illu_fea)


class RetinexFormer_IANS_v3_GI(nn.Module):
    """YAML type: RetinexFormer_IANS_v3_GI"""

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
    ):
        super(RetinexFormer_IANS_v3_GI, self).__init__()

        self.stage = int(stage)

        self.body = nn.Sequential(
            *[
                RetinexFormer_IANS_v3_GI_Single_Stage(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    n_feat=n_feat,
                    level=2,
                    num_blocks=list(num_blocks),
                    ians_hidden_channels=ians_hidden_channels,
                    ians_max_scale=ians_max_scale,
                    ians_init_scale=ians_init_scale,
                    ians_pool_size=ians_pool_size,
                    ians_reliability_pool_size=ians_reliability_pool_size,
                    ians_noise_bound=ians_noise_bound,
                )
                for _ in range(self.stage)
            ]
        )

    def forward(self, x):
        return self.body(x)
