# MNAD — Multi-Memory Anomaly Detection with Appearance Improvements

<p align="center"><img src="./MNAD_files/overview.png" alt="no_image" width="40%" height="40%" /><img src="./MNAD_files/teaser.png" alt="no_image" width="60%" height="60%" /></p>

This repository builds on the MNAD framework (CVPR 2020) with subspace multi-memory, multi-scale RGB fusion, top-k sparse memory retrieval, memory margin sparsity, and patch-level anomaly scoring.

**Base paper:** [Learning Memory-guided Normality for Anomaly Detection](http://openaccess.thecvf.com/content_CVPR_2020/papers/Park_Learning_Memory-Guided_Normality_for_Anomaly_Detection_CVPR_2020_paper.pdf) — [[website](https://cvlab.yonsei.ac.kr/projects/MNAD/)]

**Margin loss adapted from:** [MAAM-Net: Memory Attention-Aware Multi-Task Network](https://ieeexplore.ieee.org/document/10376182)

## Dependencies
* Python 3.8+
* PyTorch 2.x
* Numpy, Sklearn, OpenCV

## Datasets
* USCD Ped2 [[dataset](https://github.com/StevenLiuWen/ano_pred_cvpr2018)]
* CUHK Avenue [[dataset](https://github.com/StevenLiuWen/ano_pred_cvpr2018)]
* ShanghaiTech [[dataset](https://github.com/StevenLiuWen/ano_pred_cvpr2018)]

Download into ``dataset/<type>/{training,testing}/frames/``, like ``./dataset/ped2/training/frames/``

## Architecture

```
Input: [B, 12, 256, 256] (4 stacked RGB frames)
  │
  ├── Encoder → [B, 512, 32, 32] + skip features
  │   └── [Optional] MultiScaleFusion (--multiscale)
  │
  ├── Memory: single bank or N subspace banks (--memory_mode multi --num_memories N)
  │   ├── Top-k sparse retrieval (--topk N)
  │   ├── Margin sparsity loss (--loss_margin W, --margin T)
  │   └── Diversity loss (--loss_diversity W)
  │
  └── Decoder (U-Net with skips) → [B, 3, 256, 256] (predicted frame)

Loss: MSE(pred, target) + compactness + separateness + diversity + margin
```

### Modes
| Mode | Flag | Description |
|---|---|---|
| Single memory | `--memory_mode single` | Original MNAD single memory bank (512 dim) |
| Multi-memory | `--memory_mode multi --num_memories N` | Subspace memory: split bottleneck into N groups (512/N dim each) |

### Appearance Improvements (all additive, controlled by independent flags)

| Feature | Flags | Effect |
|---|---|---|
| Multi-scale fusion | `--multiscale` | Pools skip features into bottleneck via 1×1 conv |
| Top-k retrieval | `--topk N` | Hard-prunes memory attention to top-k items |
| Diversity loss | `--loss_diversity W` | Intra-bank pairwise cosine penalty |
| Margin loss | `--loss_margin W --margin T` | MAAM-Net-style attention sparsity (gap penalty) |
| Patch scoring | `--patch_size N --patch_agg {max\|topk_mean}` | Evaluation only: local anomaly scoring |

## Training

```bash
# Multi-memory baseline
python Train.py --memory_mode multi --num_memories 2 --dataset_type ped2 --exp_dir log

# With all improvements
python Train.py --memory_mode multi --num_memories 2 --multiscale --topk 2 \
  --loss_margin 0.1 --loss_diversity 0.01 --dataset_type ped2 --exp_dir log

# Reconstruction baseline (original MNAD)
python Train.py --method recon --loss_compact 0.01 --loss_separate 0.01 --t_length 2
```

## Evaluation

```bash
# Global scoring
python Evaluate.py --dataset_type ped2 \
  --model_dir model.pth --m_items_dir keys.pt

# Patch-level scoring (top 25% patches)
python Evaluate.py --dataset_type ped2 \
  --model_dir model.pth --m_items_dir keys.pt \
  --patch_size 16 --patch_agg topk_mean

# Patch max (worst patch)
python Evaluate.py --dataset_type ped2 \
  --model_dir model.pth --m_items_dir keys.pt \
  --patch_size 16 --patch_agg max

# Reconstruction evaluation
python Evaluate.py --method recon --t_length 2 --alpha 0.7 --th 0.015 \
  --dataset_type ped2 --model_dir model.pth --m_items_dir keys.pt
```

## Results (PED2, 60-epoch runs)

| Config | Global AUC | Patch AUC (16, topk_mean) |
|---|---|---|
| Multi-memory baseline | ~96.0% | 94.29% |
| + margin 0.01 | ~93.0% | 94.23% |
| + margin 0.05 | 94.87% | 95.14% |
| + margin 0.1 + topk 2 | **95.09%** | **95.21%** |

Scoring formula: `anomaly_score = α × (1 - PSNR_norm) + (1-α) × compactness_norm` (higher = anomalous). Labels: 0 = normal, 1 = anomaly.

## Bibtex

MNAD (base framework):
```
@inproceedings{park2020learning,
  title={Learning Memory-guided Normality for Anomaly Detection},
  author={Park, Hyunjong and Noh, Jongyoun and Ham, Bumsub},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={14372--14381},
  year={2020}
}
```

MAAM-Net (margin loss inspiration):
```
@article{shang2023maam,
  title={MAAM-Net: Memory Attention-Aware Multi-Task Network},
  author={Shang, Yihao and others},
  journal={IEEE Transactions on Circuits and Systems for Video Technology},
  year={2023}
}
```
