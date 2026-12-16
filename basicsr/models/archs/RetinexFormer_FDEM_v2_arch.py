# -*- coding: utf-8 -*-
"""
RetinexFormer + FDEM-v2

改进目标：
1. 只增强高频残差，不再直接学习低频结构分支；
2. 输出投影零初始化，使模块初始状态严格等价于恒等映射；
3. 使用有界残差系数，最大不超过 fdem_max_scale；
4. 同时使用通道门控与空间门控，只在细节显著区域增强。

放置路径：
D:\Project\Retinexformer\basicsr\models\archs\RetinexFormer_FDEM_v2_arch.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.models.archs.RetinexFormer_arch import (
    Denoiser,
    Illumination_Estimator,
)


class FrequencyDetailEnhancementV2(nn.Module):
    """保守型高频细节增强模块。

    Args:
        dim (int): 输入输出通道数。
        reduction (int): 通道门控压缩比例。
        max_scale (float): 残差增强强度上限。
        pool_size (int): 低通滤波核大小，必须为奇数。
    """

    def __init__(
        self,
        dim=40,
        reduction=4,
        max_scale=0.1,
        pool_size=5,
    ):
        super(FrequencyDetailEnhancementV2, self).__init__()

        if dim <= 0:
            raise ValueError("dim 必须大于 0。")
        if reduction <= 0:
            raise ValueError("reduction 必须大于 0。")
        if max_scale <= 0:
            raise ValueError("max_scale 必须大于 0。")
        if pool_size <= 0 or pool_size % 2 == 0:
            raise ValueError("pool_size 必须是正奇数。")

        hidden = max(dim // reduction, 4)

        self.pool_size = int(pool_size)
        self.max_scale = float(max_scale)

        # 仅处理高频残差，避免直接扰动低频亮度和结构。
        self.detail_extractor = nn.Sequential(
            nn.Conv2d(
                dim,
                dim,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=dim,
                bias=False,
            ),
            nn.GELU(),
            nn.Conv2d(
                dim,
                dim,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
            ),
            nn.GELU(),
            nn.Conv2d(
                dim,
                dim,
                kernel_size=3,
                stride=1,
                padding=2,
                dilation=2,
                groups=dim,
                bias=False,
            ),
            nn.GELU(),
        )

        # 高频能量驱动的通道门控。
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, dim, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        # 高频能量驱动的空间门控。
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=3, stride=1, padding=1, bias=True),
            nn.Sigmoid(),
        )

        # 零初始化：训练开始时 FDEM-v2 严格等价于恒等映射。
        self.out_proj = nn.Conv2d(
            dim,
            dim,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        nn.init.zeros_(self.out_proj.weight)

        # 有界残差门控：
        # sigmoid(0)=0.5，因此初始上限系数为 0.5*max_scale；
        # 但由于 out_proj 为零，初始实际残差仍严格为零。
        self.scale_logit = nn.Parameter(
            torch.tensor(0.0, dtype=torch.float32)
        )

    def current_scale(self):
        """返回当前有界残差系数。"""
        return self.max_scale * torch.sigmoid(self.scale_logit)

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                "FDEM-v2 输入必须是 BCHW 四维张量，当前维度为：{}".format(
                    x.ndim
                )
            )

        pad = self.pool_size // 2

        low = F.avg_pool2d(
            x,
            kernel_size=self.pool_size,
            stride=1,
            padding=pad,
            count_include_pad=False,
        )
        high = x - low
        high_energy = high.abs()

        detail = self.detail_extractor(high)

        channel_weight = self.channel_gate(high_energy)
        spatial_weight = self.spatial_gate(
            high_energy.mean(dim=1, keepdim=True)
        )

        detail = detail * channel_weight * spatial_weight
        detail = self.out_proj(detail)

        return x + self.current_scale() * detail


class Denoiser_FDEM_V2(Denoiser):
    """在原始 Denoiser 的 embedding 后插入一个 FDEM-v2。"""

    def __init__(
        self,
        in_dim=3,
        out_dim=3,
        dim=31,
        level=2,
        num_blocks=(2, 4, 4),
        fdem_reduction=4,
        fdem_max_scale=0.1,
        fdem_pool_size=5,
    ):
        super(Denoiser_FDEM_V2, self).__init__(
            in_dim=in_dim,
            out_dim=out_dim,
            dim=dim,
            level=level,
            num_blocks=list(num_blocks),
        )

        self.fdem_v2 = FrequencyDetailEnhancementV2(
            dim=dim,
            reduction=fdem_reduction,
            max_scale=fdem_max_scale,
            pool_size=fdem_pool_size,
        )

    def forward(self, x, illu_fea):
        fea = self.embedding(x)
        fea = self.fdem_v2(fea)

        fea_encoder = []
        illu_fea_list = []

        for (
            igab,
            fea_downsample,
            illu_fea_downsample,
        ) in self.encoder_layers:
            fea = igab(fea, illu_fea)
            illu_fea_list.append(illu_fea)
            fea_encoder.append(fea)

            fea = fea_downsample(fea)
            illu_fea = illu_fea_downsample(illu_fea)

        fea = self.bottleneck(fea, illu_fea)

        for i, (
            fea_upsample,
            fusion,
            igab,
        ) in enumerate(self.decoder_layers):
            fea = fea_upsample(fea)

            skip = fea_encoder[self.level - 1 - i]
            fea = fusion(torch.cat([fea, skip], dim=1))

            illu_fea = illu_fea_list[self.level - 1 - i]
            fea = igab(fea, illu_fea)

        return self.mapping(fea) + x


class RetinexFormer_FDEM_V2_Single_Stage(nn.Module):
    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        n_feat=31,
        level=2,
        num_blocks=(1, 1, 1),
        fdem_reduction=4,
        fdem_max_scale=0.1,
        fdem_pool_size=5,
    ):
        super(RetinexFormer_FDEM_V2_Single_Stage, self).__init__()

        self.estimator = Illumination_Estimator(n_feat)

        self.denoiser = Denoiser_FDEM_V2(
            in_dim=in_channels,
            out_dim=out_channels,
            dim=n_feat,
            level=level,
            num_blocks=list(num_blocks),
            fdem_reduction=fdem_reduction,
            fdem_max_scale=fdem_max_scale,
            fdem_pool_size=fdem_pool_size,
        )

    def forward(self, img):
        illu_fea, illu_map = self.estimator(img)
        input_img = img * illu_map + img
        output_img = self.denoiser(input_img, illu_fea)
        return output_img


class RetinexFormer_FDEM_V2(nn.Module):
    """RetinexFormer 的 FDEM-v2 单模块版本。

    YAML:
        type: RetinexFormer_FDEM_V2
    """

    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        n_feat=31,
        stage=3,
        num_blocks=(1, 1, 1),
        fdem_reduction=4,
        fdem_max_scale=0.1,
        fdem_pool_size=5,
    ):
        super(RetinexFormer_FDEM_V2, self).__init__()

        self.stage = stage

        self.body = nn.Sequential(
            *[
                RetinexFormer_FDEM_V2_Single_Stage(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    n_feat=n_feat,
                    level=2,
                    num_blocks=list(num_blocks),
                    fdem_reduction=fdem_reduction,
                    fdem_max_scale=fdem_max_scale,
                    fdem_pool_size=fdem_pool_size,
                )
                for _ in range(stage)
            ]
        )

    def forward(self, x):
        return self.body(x)
