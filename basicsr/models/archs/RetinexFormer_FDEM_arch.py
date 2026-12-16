# -*- coding: utf-8 -*-
"""
RetinexFormer + FDEM (Frequency Detail Enhancement Module)

放置路径：
D:\Project\Retinexformer\basicsr\models\archs\RetinexFormer_FDEM_arch.py

设计：
- 不修改原始 RetinexFormer_arch.py；
- 复用原始 Illumination_Estimator 和 Denoiser；
- 在 Denoiser 的输入嵌入特征后插入一个轻量 FDEM；
- 用 3x3 平均池化将特征近似分为低频结构和高频残差；
- 使用深度可分离卷积提取两支信息并自适应融合；
- 输入输出形状完全一致，可直接沿用原训练框架。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.models.archs.RetinexFormer_arch import (
    Denoiser,
    Illumination_Estimator,
)


class FrequencyDetailEnhancement(nn.Module):
    """轻量频率细节增强模块。

    Args:
        dim (int): 输入与输出通道数。
        reduction (int): 通道门控的压缩比例。
        init_scale (float): 细节残差分支的初始强度。
    """

    def __init__(self, dim=40, reduction=4, init_scale=0.1):
        super(FrequencyDetailEnhancement, self).__init__()

        if dim <= 0:
            raise ValueError("dim 必须大于 0。")
        if reduction <= 0:
            raise ValueError("reduction 必须大于 0。")

        hidden = max(dim // reduction, 4)

        # 低频结构分支
        self.low_branch = nn.Sequential(
            nn.Conv2d(
                dim, dim, kernel_size=3, stride=1, padding=1,
                groups=dim, bias=False
            ),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=False),
        )

        # 高频细节分支
        self.high_branch = nn.Sequential(
            nn.Conv2d(
                dim, dim, kernel_size=3, stride=1, padding=1,
                groups=dim, bias=False
            ),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=False),
        )

        # 低频与高频融合
        self.fuse = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, stride=1, bias=False),
            nn.GELU(),
            nn.Conv2d(
                dim, dim, kernel_size=3, stride=1, padding=1,
                groups=dim, bias=False
            ),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, bias=False),
        )

        # 通道自适应门控
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, dim, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        # 小残差系数避免训练初期破坏原始特征
        self.res_scale = nn.Parameter(
            torch.tensor(float(init_scale), dtype=torch.float32)
        )

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                "FDEM 输入必须是 BCHW 四维张量，当前维度为：{}".format(x.ndim)
            )

        # 空间低通近似；high = 原特征 - 低频结构
        low = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        high = x - low

        low_feature = self.low_branch(low)
        high_feature = self.high_branch(high)

        detail = self.fuse(
            torch.cat([low_feature, high_feature], dim=1)
        )
        detail = detail * self.channel_gate(x)

        return x + self.res_scale * detail


class Denoiser_FDEM(Denoiser):
    """在原始 Denoiser 的 embedding 后加入单个 FDEM。"""

    def __init__(
        self,
        in_dim=3,
        out_dim=3,
        dim=31,
        level=2,
        num_blocks=(2, 4, 4),
        fdem_reduction=4,
        fdem_scale=0.1,
    ):
        super(Denoiser_FDEM, self).__init__(
            in_dim=in_dim,
            out_dim=out_dim,
            dim=dim,
            level=level,
            num_blocks=list(num_blocks),
        )

        self.fdem = FrequencyDetailEnhancement(
            dim=dim,
            reduction=fdem_reduction,
            init_scale=fdem_scale,
        )

    def forward(self, x, illu_fea):
        # Input projection
        fea = self.embedding(x)

        # 仅插入一个 FDEM，形成严格单模块消融
        fea = self.fdem(fea)

        # Encoder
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

        # Bottleneck
        fea = self.bottleneck(fea, illu_fea)

        # Decoder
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

        # Mapping + image residual
        out = self.mapping(fea) + x
        return out


class RetinexFormer_FDEM_Single_Stage(nn.Module):
    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        n_feat=31,
        level=2,
        num_blocks=(1, 1, 1),
        fdem_reduction=4,
        fdem_scale=0.1,
    ):
        super(RetinexFormer_FDEM_Single_Stage, self).__init__()

        self.estimator = Illumination_Estimator(n_feat)

        self.denoiser = Denoiser_FDEM(
            in_dim=in_channels,
            out_dim=out_channels,
            dim=n_feat,
            level=level,
            num_blocks=list(num_blocks),
            fdem_reduction=fdem_reduction,
            fdem_scale=fdem_scale,
        )

    def forward(self, img):
        illu_fea, illu_map = self.estimator(img)
        input_img = img * illu_map + img
        output_img = self.denoiser(input_img, illu_fea)
        return output_img


class RetinexFormer_FDEM(nn.Module):
    """RetinexFormer 的 FDEM 单模块版本。

    YAML 中的 network_g.type 必须写：
        type: RetinexFormer_FDEM
    """

    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        n_feat=31,
        stage=3,
        num_blocks=(1, 1, 1),
        fdem_reduction=4,
        fdem_scale=0.1,
    ):
        super(RetinexFormer_FDEM, self).__init__()

        self.stage = stage

        modules_body = [
            RetinexFormer_FDEM_Single_Stage(
                in_channels=in_channels,
                out_channels=out_channels,
                n_feat=n_feat,
                level=2,
                num_blocks=list(num_blocks),
                fdem_reduction=fdem_reduction,
                fdem_scale=fdem_scale,
            )
            for _ in range(stage)
        ]

        self.body = nn.Sequential(*modules_body)

    def forward(self, x):
        return self.body(x)
