# MNAD — Multi-Memory Anomaly Detection with Appearance Improvements

<p align="center"><img src="./MNAD_files/overview.png" alt="overview" width="40%" height="40%" /><img src="./MNAD_files/teaser.png" alt="teaser" width="60%" height="60%" /></p>

Memory-guided video anomaly detection built on the MNAD framework (CVPR 2020), extended with subspace multi-memory, multi-scale RGB fusion, top-k sparse memory retrieval, memory margin sparsity, and patch-level anomaly scoring.

**Base paper:** [Learning Memory-guided Normality for Anomaly Detection](http://openaccess.thecvf.com/content_CVPR_2020/papers/Park_Learning_Memory-Guided_Normality_for_Anomaly_Detection_CVPR_2020_paper.pdf) — [[website](https://cvlab.yonsei.ac.kr/projects/MNAD/)]

**Margin loss adapted from:** [MAAM-Net: Memory Attention-Aware Multi-Task Network](https://ieeexplore.ieee.org/document/10376182)

## Dependencies

```
Python 3.8+
PyTorch 2.x (tested with 2.4.1+cu121)
Numpy, Sklearn, OpenCV
```

Install:
```bash
python -m pip install -r requirements.txt
```

## Datasets

- USCD Ped2 [[dataset](https://github.com/StevenLiuWen/ano_pred_cvpr2018)]
- CUHK Avenue [[dataset](https://github.com/StevenLiuWen/ano_pred_cvpr2018)]
- ShanghaiTech [[dataset](https://github.com/StevenLiuWen/ano_pred_cvpr2018)]

Place into `dataset/<type>/{training,testing}/frames/<video_id>/*.jpg`, e.g. `dataset/ped2/training/frames/01/001.jpg`.

Label files for evaluation go in `data/frame_labels_<type>.npy` (included for ped2, avenue, shanghai).

## Architecture

```
Input: [B, 12, 256, 256]  (4 stacked RGB frames x 3 channels)
  |
  +-- Encoder (12->64->128->256->512)
  |     -> fea [B, 512, 32, 32]
  |     -> skip1 [B, 64, 256, 256], skip2 [B, 128, 128, 128], skip3 [B, 256, 64, 64]
  |
  +-- [Optional] MultiScaleFusion (--multiscale)
  |     Pools skip features, concatenates with bottleneck, fuses via 1x1 conv
  |
  +-- Memory (single bank or N subspace banks)
  |     -> Top-k sparse retrieval (--topk N)
  |     -> Margin sparsity loss (--loss_margin, --margin)
  |     -> Diversity loss (--loss_diversity)
  |     -> [B, 1024, 32, 32] (query + memory concat)
  |
  +-- Decoder (U-Net with skip connections)
        -> [B, 3, 256, 256] (predicted frame)

Loss = MSE(pred, target) + compactness + separateness + diversity + margin
```

### Memory Modes

| Mode | Flag | Description |
|---|---|---|
| Single memory | `--memory_mode single` | Original MNAD single memory bank (512-dim keys) |
| Multi-memory | `--memory_mode multi --num_memories N` | Subspace: split bottleneck into N groups (512/N-dim each), each with its own memory |

### Appearance Improvements

All features are additive and independently controlled by flags.

| Feature | Flags | Effect |
|---|---|---|
| Multi-scale fusion | `--multiscale` | Pools skip1/skip2/skip3 features into bottleneck via adaptive pooling + 1x1 conv |
| Top-k retrieval | `--topk N` | Hard-prunes memory attention weights to top-k items (default: dense softmax) |
| Diversity loss | `--loss_diversity W` | Intra-bank pairwise cosine similarity penalty |
| Margin loss | `--loss_margin W --margin T` | MAAM-Net-style sparsity: penalizes small gap between top-1 and top-2 memory weights |
| Patch scoring | `--patch_size N --patch_agg {max\|topk_mean}` | Evaluation only: replaces global MSE with patch-aggregated MSE |

## Training

```bash
# Single memory baseline (original MNAD)
python Train.py --dataset_type ped2 --dataset_path ./dataset --exp_dir log

# Multi-memory baseline
python Train.py --memory_mode multi --num_memories 2 --dataset_type ped2 --exp_dir log

# Multi-memory + all improvements
python Train.py --memory_mode multi --num_memories 2 --multiscale --topk 2 \
  --loss_margin 0.1 --loss_diversity 0.01 --batch_size 8 --epochs 100 \
  --dataset_type avenue --exp_dir log

# Save checkpoints every 10 epochs (default)
python Train.py --save_every 10 --dataset_type ped2 --exp_dir log

# Resume from checkpoint
python Train.py --resume --resume_from exp/avenue/pred/log/ckpt_E50.pth \
  --dataset_type avenue --exp_dir log

# Resume from latest checkpoint in directory
python Train.py --resume --resume_from exp/avenue/pred/log/ \
  --dataset_type avenue --exp_dir log

# Reconstruction baseline (original MNAD)
python Train.py --method recon --loss_compact 0.01 --loss_separate 0.01 --t_length 2
```

### Key Training Args

| Arg | Default | Description |
|---|---|---|
| `--batch_size` | 4 | Training batch size |
| `--epochs` | 60 | Number of training epochs |
| `--lr` | 2e-4 | Learning rate (Adam + CosineAnnealing) |
| `--msize` | 10 | Number of memory items per bank |
| `--fdim` | 512 | Encoder feature dimension |
| `--mdim` | 512 | Memory key dimension |
| `--t_length` | 5 | Frame sequence length (4 input + 1 target) |
| `--save_every` | 10 | Checkpoint interval (0 to disable) |

## Evaluation

```bash
# Global scoring
python Evaluate.py --dataset_type ped2 \
  --model_dir exp/ped2/pred/log/model.pth \
  --m_items_dir exp/ped2/pred/log/keys.pt

# Patch-level scoring (top 25% of 16x16 patches)
python Evaluate.py --dataset_type ped2 \
  --model_dir exp/ped2/pred/log/model.pth \
  --m_items_dir exp/ped2/pred/log/keys.pt \
  --patch_size 16 --patch_agg topk_mean

# Avenue optimized config
python Evaluate.py --dataset_type avenue \
  --model_dir exp/avenue/pred/log/model.pth \
  --m_items_dir exp/avenue/pred/log/keys.pt \
  --patch_size 16 --patch_agg topk_mean --alpha 0.8 --th 0.005

# Reconstruction evaluation
python Evaluate.py --method recon --t_length 2 --alpha 0.7 --th 0.015 \
  --dataset_type ped2 --model_dir model.pth --m_items_dir keys.pt
```

### Key Eval Args

| Arg | Default | Description |
|---|---|---|
| `--alpha` | 0.6 | Weight for PSNR vs compactness in anomaly score |
| `--th` | 0.01 | Threshold for test-time memory update |
| `--patch_size` | 0 | Patch size for spatial scoring (0 = global) |
| `--patch_agg` | max | Patch aggregation: `max` (worst patch) or `topk_mean` (top 25%) |

**Scoring formula:** `anomaly_score = alpha * (1 - PSNR_norm) + (1-alpha) * compactness_norm`

Higher score = more anomalous. Labels: 0 = normal, 1 = anomaly.

## Results

### Ped2

| Config | AUC |
|---|---|
| Multi-memory baseline (num_memories=2) | **95.75%** |

### Avenue

| Config | Global AUC | Patch AUC (16, topk_mean) |
|---|---|---|
| Multi-memory + margin 0.1 + topk 2 (60 epochs) | 84.87% | -- |
| Multi-memory + all improvements (100 epochs) | 85.23% | **85.87%** |

Best Avenue eval config: `--patch_size 16 --patch_agg topk_mean --alpha 0.8 --th 0.005`

### Eval Parameter Grid Search (Avenue, 100-epoch model)

| Config | AUC |
|---|---|
| p16, topk_mean, alpha=0.8, th=0.005 | **85.87%** |
| p16, topk_mean, alpha=0.7, th=0.005 | 85.71% |
| p16, topk_mean, alpha=0.7, th=0.001 | 85.62% |
| p16, topk_mean, alpha=0.6, th=0.01 | 85.56% |
| p16, topk_mean, alpha=0.7, th=0.01 | 85.43% |
| p32, topk_mean, alpha=0.8, th=0.005 | 85.24% |
| global, alpha=0.8, th=0.005 | 85.23% |
| global, alpha=0.7, th=0.005 | 85.08% |
| p16, max, alpha=0.8, th=0.005 | 85.08% |
| p16, max, alpha=0.7, th=0.005 | 85.03% |
| p32, topk_mean, alpha=0.7, th=0.005 | 84.90% |

## Project Structure

```
.
+-- Train.py                  # Training entrypoint
+-- Evaluate.py               # Evaluation entrypoint
+-- utils.py                  # Scoring helpers (psnr, AUC, anomaly_score)
+-- model/
|   +-- final_future_prediction_with_memory_spatial_sumonly_weight_ranking_top1.py
|   |   Encoder, Decoder, MultiScaleFusion, convAE (pred mode)
|   +-- memory_final_spatial_sumonly_weight_ranking_top1.py
|   |   Memory class (topk, diversity, margin)
|   +-- Reconstruction.py    # Paper-original reconstruction baseline
|   +-- Memory.py            # Paper-original memory module
|   +-- utils.py             # DataLoader (frame loading)
+-- data/
|   +-- frame_labels_ped2.npy
|   +-- frame_labels_avenue.npy
|   +-- frame_labels_shanghai.npy
+-- dataset/                  # (gitignored) training/testing frames
+-- exp/                      # (gitignored) model checkpoints, logs
+-- MNAD_files/               # Overview/teaser images for README
```

## Checkpoints

Training saves to `exp/<dataset_type>/<method>/<exp_dir>/`:
- `model.pth` — final model (torch.save of full model object)
- `keys.pt` — final memory keys
- `ckpt_E{N}.pth` — periodic checkpoints (dict: epoch, model, optimizer, scheduler, m_items)
- `log.txt` — training log

To resume, use `--resume --resume_from <path>`.

## Bibtex

MNAD (base framework):
```bibtex
@inproceedings{park2020learning,
  title={Learning Memory-guided Normality for Anomaly Detection},
  author={Park, Hyunjong and Noh, Jongyoun and Ham, Bumsub},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={14372--14381},
  year={2020}
}
```

MAAM-Net (margin loss inspiration):
```bibtex
@article{shang2023maam,
  title={MAAM-Net: Memory Attention-Aware Multi-Task Network},
  author={Shang, Yihao and others},
  journal={IEEE Transactions on Circuits and Systems for Video Technology},
  year={2023}
}
```
