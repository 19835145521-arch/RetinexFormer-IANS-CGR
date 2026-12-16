# -*- coding: utf-8 -*-
"""
RetinexFormer + IANS-v1
Illumination-Aware Noise Suppression（光照感知噪声抑制）

放置路径：
D:\Project\Retinexformer\basicsr\models\archs\RetinexFormer_IANS_arch.py

设计目标：
1. 不修改原始 RetinexFormer_arch.py；
2. 在光照增强图像进入原始 Denoiser 前，显式抑制暗区中容易被放大的噪声；
3. 使用原始低照度图像的暗度先验、illumination feature 和 illumination map
   共同预测抑制门控；
4. 仅估计并减去局部高频噪声残差，避免直接改写低频亮度；
5. 最终噪声投影零初始化，使训练初始状态严格等价于原始 RetinexFormer；
6. 使用有界残差系数，避免抑制强度无限增大。

注意：
“IANS”目前只是本项目的工作名称，正式论文使用前仍需完成相关工作与新颖性检索。
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.models.archs.RetinexFormer_arch import (
    Denoiser,
    Illumination_Estimator,
)


class IlluminationAwareNoiseSuppression(nn.Module):
    """光照感知噪声抑制模块。

    Args:
        illu_channels (int): illumination feature 的通道数。
        hidden_channels (int): IANS 内部通道数。
        max_scale (float): 有界噪声抑制系数上限。
        init_scale (float): 初始噪声抑制系数。
        pool_size (int): 构造局部高频残差的平均池化核大小。
    """

    def __init__(
        self,
        illu_channels=40,
        hidden_channels=16,
        max_scale=0.20,
        init_scale=0.10,
        pool_size=3,
    ):
        super(IlluminationAwareNoiseSuppression, self).__init__()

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

        self.pool_size = int(pool_size)
        self.max_scale = float(max_scale)

        # 图像分支输入：
        # 3 通道增强图像 + 3 通道局部高频残差。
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

        # 光照特征投影。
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

        # 融合图像高频信息和光照表示，估计噪声特征。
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

        # 输出三通道噪声残差。
        # 零初始化保证初始 IANS 输出为严格恒等映射。
        self.noise_out = nn.Conv2d(
            hidden_channels,
            3,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        nn.init.zeros_(self.noise_out.weight)

        # 门控输入：
        # illumination feature + 1通道暗度先验 + 1通道增益先验。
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

        # 使初始有界系数等于 init_scale。
        ratio = float(init_scale) / float(max_scale)
        initial_logit = math.log(ratio / (1.0 - ratio))
        self.scale_logit = nn.Parameter(
            torch.tensor(initial_logit, dtype=torch.float32)
        )

    def current_scale(self):
        """返回当前有界噪声抑制系数。"""
        return self.max_scale * torch.sigmoid(self.scale_logit)

    def forward(
        self,
        enhanced_img,
        low_img,
        illu_fea,
        illu_map,
    ):
        """执行光照感知噪声抑制。

        Args:
            enhanced_img: 原始 RetinexFormer 的光照增强结果，B×3×H×W。
            low_img: 原始低照度输入，B×3×H×W。
            illu_fea: illumination feature，B×C×H×W。
            illu_map: illumination map，B×3×H×W。
        """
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

        pad = self.pool_size // 2

        # 高频候选：增强图像减去局部低频结构。
        local_mean = F.avg_pool2d(
            enhanced_img,
            kernel_size=self.pool_size,
            stride=1,
            padding=pad,
            count_include_pad=False,
        )
        high_residual = enhanced_img - local_mean

        image_feature = self.image_encoder(
            torch.cat([enhanced_img, high_residual], dim=1)
        )
        illumination_feature = self.illumination_encoder(illu_fea)

        noise_feature = self.noise_fusion(
            torch.cat(
                [image_feature, illumination_feature],
                dim=1,
            )
        )
        predicted_noise = self.noise_out(noise_feature)

        # 暗度先验：原始输入越暗，值越接近 1。
        # 训练数据通常位于 [0, 1]；clamp 保证数值稳定。
        darkness_prior = (
            1.0 - low_img.mean(dim=1, keepdim=True)
        ).clamp(0.0, 1.0)

        # 增益先验不对 illumination map 做物理符号假设，
        # 只使用其绝对幅值并压缩到 [0, 1]。
        gain_prior = torch.tanh(
            illu_map.abs().mean(dim=1, keepdim=True)
        )

        learned_gate = self.gate(
            torch.cat(
                [illu_fea, darkness_prior, gain_prior],
                dim=1,
            )
        )

        # 显式暗度约束使亮区少抑制、暗区多抑制。
        suppression_gate = learned_gate * darkness_prior

        # 仅减去预测噪声，不进行硬裁剪，保持原模型数值路径。
        output = (
            enhanced_img
            - self.current_scale()
            * suppression_gate
            * predicted_noise
        )
        return output


class RetinexFormer_IANS_Single_Stage(nn.Module):
    """RetinexFormer 单阶段 + IANS-v1。"""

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
    ):
        super(RetinexFormer_IANS_Single_Stage, self).__init__()

        # 保持与原始 RetinexFormer 完全相同的构造顺序：
        # estimator -> denoiser。
        # IANS 放在最后构造，避免额外随机初始化改变基线公共参数。
        self.estimator = Illumination_Estimator(n_feat)

        self.denoiser = Denoiser(
            in_dim=in_channels,
            out_dim=out_channels,
            dim=n_feat,
            level=level,
            num_blocks=list(num_blocks),
        )

        self.ians = IlluminationAwareNoiseSuppression(
            illu_channels=n_feat,
            hidden_channels=ians_hidden_channels,
            max_scale=ians_max_scale,
            init_scale=ians_init_scale,
            pool_size=ians_pool_size,
        )

    def forward(self, img):
        illu_fea, illu_map = self.estimator(img)

        # 原始 RetinexFormer 光照增强路径。
        enhanced_img = img * illu_map + img

        # 在原始 Denoiser 前进行光照感知噪声抑制。
        suppressed_img = self.ians(
            enhanced_img=enhanced_img,
            low_img=img,
            illu_fea=illu_fea,
            illu_map=illu_map,
        )

        return self.denoiser(suppressed_img, illu_fea)


class RetinexFormer_IANS(nn.Module):
    """YAML 中使用：type: RetinexFormer_IANS"""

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
    ):
        super(RetinexFormer_IANS, self).__init__()

        self.stage = int(stage)

        self.body = nn.Sequential(
            *[
                RetinexFormer_IANS_Single_Stage(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    n_feat=n_feat,
                    level=2,
                    num_blocks=list(num_blocks),
                    ians_hidden_channels=ians_hidden_channels,
                    ians_max_scale=ians_max_scale,
                    ians_init_scale=ians_init_scale,
                    ians_pool_size=ians_pool_size,
                )
                for _ in range(self.stage)
            ]
        )

    def forward(self, x):
        return self.body(x)
