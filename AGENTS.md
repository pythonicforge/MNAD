# AGENTS.md

## Repo Facts
- This is a script-style PyTorch MNAD repo; run commands from the repo root because imports and paths are relative (`./dataset`, `./data`, `./exp`).
- Trust `.python-version` (`3.8.10`) and `requirements.txt` over the README's old Python 3.6/PyTorch 1.1 dependency note.
- There is no package metadata, CI, test runner, linter, or formatter config in this repo.
- `Train.py` and `Evaluate.py` are the real entrypoints.

## Data And Outputs
- `dataset/` is gitignored and expected as `dataset/<dataset_type>/{training,testing}/frames/<video_id>/*.jpg`.
- The active loader is `model/utils.py::DataLoader`; it glob-loads only `*.jpg` and converts frame filename stems to integers for sequence indexing.
- `Evaluate.py` also requires `data/frame_labels_<dataset_type>.npy`; checked-in labels exist for `ped2`, `avenue`, and `shanghai`.
- Training writes `exp/<dataset_type>/<method>/<exp_dir>/log.txt`, `model.pth`, and `keys.pt`; `exp/` is gitignored.

## Model Modes
Two clean modes — all experimental motion/flow/temporal clutter has been removed.

### `--memory_mode single` (rgb baseline)
- Original single Memory bank from the MNAD paper.
- Input: 4 stacked RGB frames → `Encoder(12→512)` → single `Memory` → `Decoder`.
- Losses: prediction (MSE) + compactness + separateness.

### `--memory_mode multi --num_memories N` (rgb multi-memory)
- Subspace multi-memory: split encoder bottleneck into N channel groups, each with its own Memory.
- Input: 4 stacked RGB frames → `Encoder(12→512)` → chunk into N → N × `Memory` → concat → `Decoder`.
- Losses: prediction + compactness + separateness + diversity (optional).

## Appearance Improvements

All are controlled by independent flags and are additive / reversible.

### Multi-scale RGB fusion (`--multiscale`)
- Adds a `MultiScaleFusion` block between encoder output and memory input.
- Pools skip features (skip1→16ch, skip2→16ch, skip3→32ch) to 32×32, concatenates with bottleneck `fea` [B,576,32,32], fuses back to [B,512,32,32] via 1×1 conv.
- Downstream shapes unchanged: memory sees [B,512,32,32], decoder sees [B,1024,32,32].
- Adds 3 adaptive pooling layers + 3 1×1 convs + 1 fusion 1×1 conv (~5K extra params).

### Top-k memory retrieval (`--topk N`)
- Overrides the dense softmax read in `Memory.read()` to only keep top-k memory item weights.
- Rest is zeroed and renormalized. Reduces memory interference.
- Applied independently per memory bank (both single and multi mode).
- Default `None` = dense (original MNAD behavior).

### Memory diversity loss (`--loss_diversity WEIGHT`)
- Intra-bank pairwise cosine similarity penalty: encourages memory items within each bank to be dissimilar.
- Added to total loss: `loss += ... + args.loss_diversity * diversity_loss`.

### Memory margin loss (`--loss_margin WEIGHT`, `--margin THRESH`)
- MAAM-Net-style margin regularizer on memory attention weights.
- Penalizes when the gap between top-1 and top-2 memory item weights falls below `margin` (default 0.1).
- Encourages sparse, selective memory retrieval — each spatial position attends to a clearly dominant prototype.
- Different from top-k: soft regularization, not hard pruning. Applied per memory bank, averaged.
- Added to total loss: `loss += ... + args.loss_margin * margin_loss`.

### Patch-level anomaly scoring (`--patch_size N`, `--patch_agg {max|topk_mean}`)
- During evaluation only. Replaces global MSE with patch-aggregated MSE.
- Error map divided into `patch_size × patch_size` regions; patches scored, then aggregated.
- `--patch_agg max`: worst patch error = frame score (most sensitive to local anomalies).
- `--patch_agg topk_mean`: mean of top-25% patches = frame score (more robust).
- `--patch_size 0` (default): global scoring (original behavior).
- Compactness loss component unchanged.

## Architecture

```
Input: [B, 12, 256, 256]  (4 stacked RGB frames × 3 channels)
  │
  ├── Encoder(12→64→128→256→512)
  │     → fea [B, 512, 32, 32]
  │     → skip1 [B, 64, 256, 256]
  │     → skip2 [B, 128, 128, 128]
  │     → skip3 [B, 256, 64, 64]
  │
  ├── [Optional] MultiScaleFusion (if --multiscale)
  │     → fea still [B, 512, 32, 32]
  │
  ├── Memory (single or multi, with optional top-k)
  │     → [B, 1024, 32, 32]  (concatenated query+mem for multi, or 2×feat_dim)
  │
  ├── Decoder (U-Net style with skip connections)
  │     → [B, 3, 256, 256]  (predicted frame)
```

## Commands
- Install dependencies: `python -m pip install -r requirements.txt`.
- Syntax-only sanity check: `python -m py_compile Train.py Evaluate.py model/*.py utils.py data/*.py`.
- Train RGB single memory: `python Train.py --dataset_path ./dataset --dataset_type ped2 --exp_dir log`.
- Train RGB multi-memory: `python Train.py --memory_mode multi --num_memories 2 --dataset_type ped2 --exp_dir log`.
- Train with multi-scale: `python Train.py --memory_mode multi --num_memories 2 --multiscale --dataset_type ped2 --exp_dir log`.
- Train with top-k: `python Train.py --memory_mode multi --num_memories 2 --topk 2 --dataset_type ped2 --exp_dir log`.
- Train with diversity: `python Train.py --memory_mode multi --num_memories 2 --loss_diversity 0.01 --dataset_type ped2 --exp_dir log`.
- Train with all: `python Train.py --memory_mode multi --num_memories 2 --multiscale --topk 2 --loss_diversity 0.01 --dataset_type ped2 --exp_dir log`.
- Evaluate: `python Evaluate.py --dataset_type ped2 --model_dir exp/ped2/pred/log/model.pth --m_items_dir exp/ped2/pred/log/keys.pt`.
- Evaluate with patch scoring: `python Evaluate.py ... --patch_size 16`.
- Save checkpoints every 10 epochs (default): `--save_every 10`. Saves `ckpt_E{N}.pth` with model, optimizer, scheduler, and memory keys.
- Resume training from checkpoint: `python Train.py --resume --resume_from exp/avenue/pred/log/ckpt_E50.pth --dataset_type avenue ...` (same hyperparams).
- Resume from latest checkpoint in directory: `python Train.py --resume --resume_from exp/avenue/pred/log/ --dataset_type avenue ...`

## Loss Weights
| Flag | Default | Controls |
|---|---|---|
| `--loss_compact` | 0.1 | Memory compactness |
| `--loss_separate` | 0.1 | Memory separateness |
| `--loss_diversity` | 0.0 | Memory intra-bank diversity |
| `--loss_margin` | 0.0 | Memory attention sparsity |

## Model Files
- `model/final_future_prediction_with_memory_spatial_sumonly_weight_ranking_top1.py`: `Encoder`, `Decoder`, `MultiScaleFusion`, `convAE`. Supports `single` and `multi` memory modes.
- `model/memory_final_spatial_sumonly_weight_ranking_top1.py`: `Memory` class (clean, dead code removed). Supports `topk` read and `diversity_loss`.
- `model/Reconstruction.py` and `model/Memory.py`: Paper-original reconstruction baseline — untouched.
- `model/utils.py`: DataLoader — unchanged.

## Evaluation
- Scoring: `anomaly_score = α * (1 - PSNR_norm) + (1-α) * compactness_norm`. Higher = more anomalous.
- Labels: 0 = normal, 1 = anomaly. AUC computed with these directly (no inversion).

## Runtime Gotchas
- `Train.py` and `Evaluate.py` set `CUDA_VISIBLE_DEVICES` but then unconditionally call `.cuda()`, so CPU-only runs fail.
- `--gpus` uses `nargs='+'`; pass GPU ids space-separated, e.g. `--gpus 0 1`, not `--gpus 0,1`.
- Checkpoints are saved with `torch.save(model, ...)`, so renaming or moving model classes/modules can break loading existing `model.pth` files. Periodic checkpoints (`ckpt_E*.pth`) use a dict format and also store optimizer/scheduler/memory state for `--resume`.
- `--num_memories` only applies to `multi` mode; ignored for `single`.
- Reconstruction (`--method recon`) has a pre-existing input channel mismatch with the default `--t_length 5`. Use `--t_length 2` for reconstruction, or expect errors.
