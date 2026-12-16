# -*- coding: utf-8 -*-
"""
RetinexFormer + FDEM-v3

设计依据：
- FDEM-v1 的双频分支在 1k–46k 略有正向作用，但无界 res_scale 后期增大；
- FDEM-v2 的高频单分支过于保守，20k 平均低于确定性基线；
- v3 保留 v1 的低频结构 + 高频细节双分支，同时加入：
  1) 零初始化输出投影；
  2) 有界残差系数；
  3) 仅保留通道门控，去掉过强的空间门控。

放置路径：
D:\Project\Retinexformer\basicsr\models\archs\RetinexFormer_FDEM_v3_arch.py
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.models.archs.RetinexFormer_arch import (
    Denoiser,
    Illumination_Estimator,
)


class FrequencyDetailEnhancementV3(nn.Module):
    """双频、零初始化、有界残差的 FDEM-v3。"""

    def __init__(
        self,
        dim=40,
        reduction=4,
        max_scale=0.15,
        init_scale=0.10,
        pool_size=3,
    ):
        super(FrequencyDetailEnhancementV3, self).__init__()

        if dim <= 0:
            raise ValueError("dim 必须大于 0。")
        if reduction <= 0:
            raise ValueError("reduction 必须大于 0。")
        if max_scale <= 0:
            raise ValueError("max_scale 必须大于 0。")
        if not (0 < init_scale < max_scale):
            raise ValueError("init_scale 必须满足 0 < init_scale < max_scale。")
        if pool_size <= 0 or pool_size % 2 == 0:
            raise ValueError("pool_size 必须为正奇数。")

        hidden = max(dim // reduction, 4)

        self.pool_size = int(pool_size)
        self.max_scale = float(max_scale)

        self.low_branch = nn.Sequential(
            nn.Conv2d(
                dim, dim, kernel_size=3, stride=1, padding=1,
                groups=dim, bias=False
            ),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=False),
        )

        self.high_branch = nn.Sequential(
            nn.Conv2d(
                dim, dim, kernel_size=3, stride=1, padding=1,
                groups=dim, bias=False
            ),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=False),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, stride=1, bias=False),
            nn.GELU(),
            nn.Conv2d(
                dim, dim, kernel_size=3, stride=1, padding=1,
                groups=dim, bias=False
            ),
            nn.GELU(),
        )

        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, dim, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        # 零初始化，保证训练开始时模块严格为恒等映射。
        self.out_proj = nn.Conv2d(
            dim, dim, kernel_size=1, stride=1, padding=0, bias=False
        )
        nn.init.zeros_(self.out_proj.weight)

        # 使初始有界系数等于 init_scale。
        ratio = float(init_scale) / float(max_scale)
        initial_logit = math.log(ratio / (1.0 - ratio))
        self.scale_logit = nn.Parameter(
            torch.tensor(initial_logit, dtype=torch.float32)
        )

    def current_scale(self):
        return self.max_scale * torch.sigmoid(self.scale_logit)

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                "FDEM-v3 输入必须是 BCHW 四维张量，当前维度为：{}".format(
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

        low_feature = self.low_branch(low)
        high_feature = self.high_branch(high)

        detail = self.fuse(
            torch.cat([low_feature, high_feature], dim=1)
        )

        # 门控由原始嵌入特征产生，保留全局结构上下文。
        detail = detail * self.channel_gate(x)
        detail = self.out_proj(detail)

        return x + self.current_scale() * detail


class Denoiser_FDEM_V3(Denoiser):
    def __init__(
        self,
        in_dim=3,
        out_dim=3,
        dim=31,
        level=2,
        num_blocks=(2, 4, 4),
        fdem_reduction=4,
        fdem_max_scale=0.15,
        fdem_init_scale=0.10,
        fdem_pool_size=3,
    ):
        super(Denoiser_FDEM_V3, self).__init__(
            in_dim=in_dim,
            out_dim=out_dim,
            dim=dim,
            level=level,
            num_blocks=list(num_blocks),
        )

        self.fdem_v3 = FrequencyDetailEnhancementV3(
            dim=dim,
            reduction=fdem_reduction,
            max_scale=fdem_max_scale,
            init_scale=fdem_init_scale,
            pool_size=fdem_pool_size,
        )

    def forward(self, x, illu_fea):
        fea = self.embedding(x)
        fea = self.fdem_v3(fea)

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


class RetinexFormer_FDEM_V3_Single_Stage(nn.Module):
    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        n_feat=31,
        level=2,
        num_blocks=(1, 1, 1),
        fdem_reduction=4,
        fdem_max_scale=0.15,
        fdem_init_scale=0.10,
        fdem_pool_size=3,
    ):
        super(RetinexFormer_FDEM_V3_Single_Stage, self).__init__()

        self.estimator = Illumination_Estimator(n_feat)

        self.denoiser = Denoiser_FDEM_V3(
            in_dim=in_channels,
            out_dim=out_channels,
            dim=n_feat,
            level=level,
            num_blocks=list(num_blocks),
            fdem_reduction=fdem_reduction,
            fdem_max_scale=fdem_max_scale,
            fdem_init_scale=fdem_init_scale,
            fdem_pool_size=fdem_pool_size,
        )

    def forward(self, img):
        illu_fea, illu_map = self.estimator(img)
        input_img = img * illu_map + img
        return self.denoiser(input_img, illu_fea)


class RetinexFormer_FDEM_V3(nn.Module):
    """YAML 中使用：type: RetinexFormer_FDEM_V3"""

    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        n_feat=31,
        stage=3,
        num_blocks=(1, 1, 1),
        fdem_reduction=4,
        fdem_max_scale=0.15,
        fdem_init_scale=0.10,
        fdem_pool_size=3,
    ):
        super(RetinexFormer_FDEM_V3, self).__init__()

        self.stage = stage

        self.body = nn.Sequential(
            *[
                RetinexFormer_FDEM_V3_Single_Stage(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    n_feat=n_feat,
                    level=2,
                    num_blocks=list(num_blocks),
                    fdem_reduction=fdem_reduction,
                    fdem_max_scale=fdem_max_scale,
                    fdem_init_scale=fdem_init_scale,
                    fdem_pool_size=fdem_pool_size,
                )
                for _ in range(stage)
            ]
        )

    def forward(self, x):
        return self.body(x)
