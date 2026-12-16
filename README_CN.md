# IANS-CGR 中文复现说明

本仓库对应 Haixu Xi、Zhiwei Zhao 的低照度图像增强研究。主实验为 LOLv2-Real，45k 迭代，三个随机种子，八种路由。并非所有补充实验均提供权重。

## 使用方法

1. 在仓库根目录按英文 README 创建 Python 3.8.20 / PyTorch 1.11.0 / CUDA 11.3 环境，并安装 requirements.txt。全新环境尚未独立验收。
2. 从原始来源取得 LOLv2，按 `data/LOLv2/Real_captured/{Train,Test}/{Low,Normal}` 放置配对 PNG。
3. 从正式 Release 下载六个权重，解压到根目录的 weights 文件夹，核对 SHA256。官方权重请从上游下载。
4. 使用 README 的 evaluate.py 命令测试单图，去掉 --limit 1 即评价整个配对目录。每次使用新的输出目录。
5. docs/TRAIN_COMMANDS.md 给出24组训练入口命令。默认仅预检查；加 --run 才训练。公开训练封装未重新执行完整45k训练。

## 验收边界

已完成六个历史权重的身份核验、六次单图推理及历史指标比较、八种基础路由的32项梯度测试、24组训练入口预检查。不能据此宣称独立完整训练复现、统计显著提升或跨域鲁棒性。原始数据集不随仓库发布。详细结果参见英文 README 与 REPRODUCIBILITY.md。
