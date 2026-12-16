# RetinexFormer-IANS-CGR

Research implementation of *Lightweight Illumination-Aware Residual Correction with Conditional Gradient Routing for Low-Light Image Enhancement*, Haixu Xi and Zhiwei Zhao, Jiangsu University of Technology. Manuscript; no acceptance or DOI is claimed.

IANS inserts a bounded illumination-conditioned RGB correction at the enhancement–denoising interface. CGR scales gradients through selected conditioning copies without altering their forward values at fixed weights. The original restoration paths remain differentiable.

## Installation

The historical environment was Windows, Python 3.8.20, PyTorch 1.11.0, torchvision 0.12.0, CUDA runtime 11.3, RTX 2080 SUPER. From the repository root, a suggested environment is:

```sh
conda create -n ians-cgr python=3.8.20 pip -y
conda activate ians-cgr
conda install pytorch=1.11.0 torchvision=0.12.0 cudatoolkit=11.3 -c pytorch
python -m pip install -r requirements.txt
```

Use the repository root as the working directory. No editable installation or CUDA extension build is required for the tested inference path. A fresh environment installation has not been independently tested; see `environment_verified.txt` for the historical environment. Use trusted checkpoints only; the legacy PyTorch loader may deserialize executable objects.

## Dataset

Obtain LOLv2 from its original distribution under its access terms (see the [Retinexformer repository](https://github.com/caiyuanhao1998/Retinexformer) for dataset and official checkpoint links). Arrange paired PNGs as `data/LOLv2/Real_captured/Train/{Low,Normal}` and `data/LOLv2/Real_captured/Test/{Low,Normal}`. The evaluator expects matching filenames. Our test archive contains 100 unique low-light hashes and 43 unique GT hashes; acquisition provenance and intended pairing have not been independently verified. No dataset is redistributed here.

## Checkpoints and evaluation

The intended v1.0.0 Release provides six fixed-45k checkpoints (alpha 0 and 1, seeds 100/200/300) and a SHA256 manifest. Extract the archive into the repository root to create `weights/`. Verify the hashes before loading. Other ablation and backbone checkpoints are not included in this release. Obtain official pretrained weights separately from upstream.

```sh
python evaluate.py --config configs/RetinexFormer_LOLv2_real_IANS_v3_GI_seed100_p128_45k.yml --weights weights/IANS_HardCGR_seed100.pth --low data/LOLv2/Real_captured/Test/Low --gt data/LOLv2/Real_captured/Test/Normal --device cuda:0 --limit 1 --out outputs/smoke
```

Omit `--limit 1` for all paired PNGs. Use a new output directory for each run. Evaluation uses FP32, window padding factor 4, clamped and rounded uint8 RGB predictions and frozen PSNR/SSIM helpers. The legacy evaluator module is retained unchanged; use `evaluate.py`, not its historical command-line interface.

## Training

```sh
python train.py --config configs/Stage41_6_GI_All_A000_Seed100_Workers8_p128_45k.yml --route All_A000
```

This defaults to a dry run. Add `--run` only to start actual training with prepared data and a fresh experiment directory. The portable wrapper is newly written, not the original historical gate controller. All 24 dry runs passed; full training through this wrapper has not been independently executed. The historical training protocol used patch 128, batch 8, eight workers, 45,000 iterations and seeds 100/200/300. `configs/` contains the corresponding eight variants per seed. See `docs/TRAIN_COMMANDS.md` for all commands. No routing setting is inferred from YAML alone.

## Results on LOLv2-Real

| Model | PSNR | SSIM |
|---|---:|---:|
| Local backbone (45k) | 21.0196 | 0.8284 |
| IANS No-CGR (45k) | 21.2044 | 0.8328 |
| IANS Hard-CGR (45k) | 21.3135 | 0.8359 |
| Official pretrained reference | 22.7940 | 0.8397 |

Local results are three-seed means. The official reference is not budget matched. The primary paired 95% confidence intervals include zero. Cross-domain findings are mixed, including negative transfer on LSRW. No SOTA or statistical significance is claimed. See `results/` and `REPRODUCIBILITY.md`.

## Citation and acknowledgements

Cite this software using `CITATION.cff` and cite Cai et al., Retinexformer (ICCV 2023), DOI: 10.1109/ICCV51070.2023.01149. Based on [Retinexformer](https://github.com/caiyuanhao1998/Retinexformer) and [BasicSR](https://github.com/XPixelGroup/BasicSR). See `LICENSE.txt` and `THIRD_PARTY_NOTICES.md` for applicable upstream terms.
