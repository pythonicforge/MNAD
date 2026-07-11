import numpy as np
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torch.nn.init as init
import torch.utils.data as data
import torch.utils.data.dataset as dataset
import torchvision.datasets as dset
import torchvision.transforms as transforms
from torch.autograd import Variable
import torchvision.utils as v_utils
import matplotlib.pyplot as plt
import cv2
import math
from collections import OrderedDict
import copy
import time
from model.utils import DataLoader
from sklearn.metrics import roc_auc_score
from utils import *
import random

import argparse
print("All imports completed successfully")


parser = argparse.ArgumentParser(description="MNAD")
parser.add_argument('--gpus', nargs='+', type=str, help='gpus')
parser.add_argument('--batch_size', type=int, default=4, help='batch size for training')
parser.add_argument('--test_batch_size', type=int, default=1, help='batch size for test')
parser.add_argument('--epochs', type=int, default=60, help='number of epochs for training')
parser.add_argument('--loss_compact', type=float, default=0.1, help='weight of the feature compactness loss')
parser.add_argument('--loss_separate', type=float, default=0.1, help='weight of the feature separateness loss')
parser.add_argument('--loss_diversity', type=float, default=0.0, help='weight of the memory diversity loss')
parser.add_argument('--loss_margin', type=float, default=0.0, help='weight of the memory margin sparsity loss')
parser.add_argument('--margin', type=float, default=0.1, help='margin threshold for memory attention sparsity')
parser.add_argument('--h', type=int, default=256, help='height of input images')
parser.add_argument('--w', type=int, default=256, help='width of input images')
parser.add_argument('--c', type=int, default=3, help='channel of input images')
parser.add_argument('--lr', type=float, default=2e-4, help='initial learning rate')
parser.add_argument('--method', type=str, default='pred', help='The target task for anoamly detection')
parser.add_argument('--t_length', type=int, default=5, help='length of the frame sequences')
parser.add_argument('--fdim', type=int, default=512, help='channel dimension of the features')
parser.add_argument('--mdim', type=int, default=512, help='channel dimension of the memory items')
parser.add_argument('--msize', type=int, default=10, help='number of the memory items')
parser.add_argument('--num_workers', type=int, default=2, help='number of workers for the train loader')
parser.add_argument('--num_workers_test', type=int, default=1, help='number of workers for the test loader')
parser.add_argument('--dataset_type', type=str, default='ped2', help='type of dataset: ped2, avenue, shanghai')
parser.add_argument('--dataset_path', type=str, default='./dataset', help='directory of data')
parser.add_argument('--exp_dir', type=str, default='log', help='directory of log')
parser.add_argument('--memory_mode', type=str, default='single', choices=['single', 'multi'], help='memory architecture')
parser.add_argument('--num_memories', type=int, default=2, help='number of memory banks (multi mode)')
parser.add_argument('--multiscale', action='store_true', help='enable multi-scale RGB feature fusion')
parser.add_argument('--multiscale_bottleneck', action='store_true', help='enable multi-scale bottleneck on encoder features')
parser.add_argument('--topk', type=int, default=None, help='top-k memory retrieval (default: None = dense)')
parser.add_argument('--save_every', type=int, default=10, help='save checkpoint every N epochs (0 to disable)')
parser.add_argument('--resume', action='store_true', help='resume training from a checkpoint')
parser.add_argument('--resume_from', type=str, default=None, help='path to checkpoint dir or .pth file to resume from')

args = parser.parse_args()

print("Python:", sys.executable)
print("Torch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())

os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
if args.gpus is None:
    gpus = "0"
    os.environ["CUDA_VISIBLE_DEVICES"]= gpus
else:
    gpus = ""
    for i in range(len(args.gpus)):
        gpus = gpus + args.gpus[i] + ","
    os.environ["CUDA_VISIBLE_DEVICES"]= gpus[:-1]

torch.backends.cudnn.enabled = True

train_folder = args.dataset_path+"/"+args.dataset_type+"/training/frames"
test_folder = args.dataset_path+"/"+args.dataset_type+"/testing/frames"

# Loading dataset
print("Loading Dataset..")
train_dataset = DataLoader(train_folder, transforms.Compose([
             transforms.ToTensor(),          
             ]), resize_height=args.h, resize_width=args.w, time_step=args.t_length-1)

test_dataset = DataLoader(test_folder, transforms.Compose([
             transforms.ToTensor(),            
             ]), resize_height=args.h, resize_width=args.w, time_step=args.t_length-1)

train_size = len(train_dataset)
test_size = len(test_dataset)

train_batch = data.DataLoader(train_dataset, batch_size = args.batch_size, 
                              shuffle=True, num_workers=args.num_workers, drop_last=True)
test_batch = data.DataLoader(test_dataset, batch_size = args.test_batch_size, 
                             shuffle=False, num_workers=args.num_workers_test, drop_last=False)
print("Dataset loading completed")

# Model setting
print("Starting model setting..")
assert args.method == 'pred' or args.method == 'recon', 'Wrong task name'
if args.method == 'pred':
    from model.final_future_prediction_with_memory_spatial_sumonly_weight_ranking_top1 import *
    input_channels = args.c * (args.t_length - 1)
    model = convAE(args.c, args.t_length, args.msize, args.fdim, args.mdim,
                   input_channels=input_channels,
                   memory_mode=args.memory_mode, num_memories=args.num_memories,
                   use_multiscale=args.multiscale, use_multiscale_bottleneck=args.multiscale_bottleneck,
                   topk=args.topk,
                   loss_diversity=args.loss_diversity,
                   use_margin=(args.loss_margin > 0), margin=args.margin)
else:
    from model.Reconstruction import *
    model = convAE(args.c, memory_size = args.msize, feature_dim = args.fdim, key_dim = args.mdim)
params = list(model.encoder.parameters()) + list(model.decoder.parameters())
if args.method == 'pred':
    if args.multiscale:
        params += list(model.multiscale_fusion.parameters())
    if args.multiscale_bottleneck:
        params += list(model.multiscale_bottleneck.parameters())
    if args.memory_mode == 'multi':
        for mem in model.memories:
            pass  # Memory has no trainable params (keys are external)
    else:
        pass
optimizer = torch.optim.Adam(params, lr = args.lr)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max =args.epochs)
model.cuda()
print("Model setting completed successfully.")

print("Model training started successfully. Check logs in /exp")
log_dir = os.path.join('./exp', args.dataset_type, args.method, args.exp_dir)
if not os.path.exists(log_dir):
    os.makedirs(log_dir)
orig_stdout = sys.stdout
log_mode = 'a' if args.resume else 'w'
f = open(os.path.join(log_dir, 'log.txt'), log_mode)
sys.stdout= f

def log_train(message):
    print(message)
    print(message, file=orig_stdout)
    f.flush()

loss_func_mse = nn.MSELoss(reduction='none')

# Training

if args.memory_mode == 'multi':
    sub_dim = args.mdim // args.num_memories
    assert args.mdim % args.num_memories == 0, 'mdim must be divisible by num_memories'
    m_items = [F.normalize(torch.rand((args.msize, sub_dim), dtype=torch.float), dim=1).cuda()
               for _ in range(args.num_memories)]
    log_train(f'Multi-memory mode: {args.num_memories} banks, sub-dim={sub_dim}')
else:
    m_items = F.normalize(torch.rand((args.msize, args.mdim), dtype=torch.float), dim=1).cuda()
    log_train('Single-memory mode')

start_epoch = 0
if args.resume:
    if args.resume_from is None:
        raise ValueError('--resume requires --resume_from to point to a checkpoint file or directory')
    ckpt_path = args.resume_from
    if os.path.isdir(ckpt_path):
        ckpts = sorted([f for f in os.listdir(ckpt_path) if f.startswith('ckpt_E') and f.endswith('.pth')])
        if not ckpts:
            raise FileNotFoundError(f'No checkpoints found in {ckpt_path}')
        ckpt_path = os.path.join(ckpt_path, ckpts[-1])
    ckpt = torch.load(ckpt_path, map_location='cuda')
    model = ckpt['model']
    optimizer.load_state_dict(ckpt['optimizer'])
    scheduler.load_state_dict(ckpt['scheduler'])
    m_items = ckpt['m_items']
    start_epoch = ckpt['epoch']
    print(f'Resumed from {ckpt_path} at epoch {start_epoch}')

training_start = time.time()

config_flags = []
config_flags.append(f'method={args.method}')
config_flags.append(f'memory={args.memory_mode}')
if args.memory_mode == 'multi':
    config_flags.append(f'num_memories={args.num_memories}')
if args.multiscale:
    config_flags.append('multiscale_fusion=ON')
if args.multiscale_bottleneck:
    config_flags.append('multiscale_bottleneck=ON')
if args.topk is not None:
    config_flags.append(f'topk={args.topk}')
if args.loss_diversity > 0:
    config_flags.append(f'diversity={args.loss_diversity}')
if args.loss_margin > 0:
    config_flags.append(f'margin={args.loss_margin}(thresh={args.margin})')
if args.resume:
    config_flags.append(f'RESUMED from epoch {start_epoch}')
log_train('Config: ' + ' | '.join(config_flags))

for epoch in range(start_epoch, args.epochs):
    labels_list = []
    model.train()
    
    epoch_start = time.time()
    epoch_loss_pixel = 0
    epoch_loss_compact = 0
    epoch_loss_separate = 0
    epoch_loss_diversity = 0
    epoch_loss_margin = 0
    epoch_batches = 0
    for j,(imgs) in enumerate(train_batch):
        
        imgs = Variable(imgs).cuda()
        
        if args.method == 'pred':
            model_input = imgs[:, :args.c * (args.t_length - 1)]
            outputs, _, _, m_items, separateness_loss, compactness_loss, diversity_loss, margin_loss = model.forward(model_input, m_items, True)
        
        else:
            outputs, _, _, m_items, separateness_loss, compactness_loss, diversity_loss, margin_loss = model.forward(imgs, m_items, True)
        
        
        optimizer.zero_grad()
        if args.method == 'pred':
            target_start = args.c * (args.t_length - 1)
            loss_pixel = torch.mean(loss_func_mse(outputs, imgs[:, target_start:]))
        else:
            loss_pixel = torch.mean(loss_func_mse(outputs, imgs))
            
        loss = loss_pixel + args.loss_compact * compactness_loss + args.loss_separate * separateness_loss + args.loss_diversity * diversity_loss + args.loss_margin * margin_loss
        loss.backward()
        optimizer.step()
        epoch_loss_pixel += loss_pixel.item()
        epoch_loss_compact += compactness_loss.item()
        epoch_loss_separate += separateness_loss.item()
        epoch_loss_diversity += diversity_loss.item()
        epoch_loss_margin += margin_loss.item()
        epoch_batches += 1
        
    scheduler.step()
    torch.cuda.empty_cache()
    current_lr = scheduler.get_last_lr()[0]
    epoch_elapsed = time.time() - epoch_start
    total_elapsed = time.time() - training_start
    avg_loss_pixel = epoch_loss_pixel / epoch_batches
    avg_loss_compact = epoch_loss_compact / epoch_batches
    avg_loss_separate = epoch_loss_separate / epoch_batches
    avg_loss_diversity = epoch_loss_diversity / epoch_batches
    avg_loss_margin = epoch_loss_margin / epoch_batches
    total_loss = avg_loss_pixel + args.loss_compact * avg_loss_compact + args.loss_separate * avg_loss_separate + args.loss_diversity * avg_loss_diversity + args.loss_margin * avg_loss_margin
    
    remaining = epoch_elapsed * (args.epochs - epoch - 1)
    hours, remainder = divmod(int(remaining), 3600)
    minutes, seconds = divmod(remainder, 60)
    eta_str = f'{hours}h{minutes:02d}m{seconds:02d}s'
    
    gpu_mem = ''
    if torch.cuda.is_available():
        gpu_mem = f' | GPU {torch.cuda.memory_allocated()/1024**2:.0f}MB'
    
    log_train('----------------------------------------')
    log_train('Epoch: {} / {} | LR: {:.2e}'.format(epoch+1, args.epochs, current_lr))
    log_train('Loss: Pred {:.6f} | Comp {:.6f} | Sep {:.6f} | Div {:.6f} | Marg {:.6f} | Total {:.6f}'.format(
        avg_loss_pixel, avg_loss_compact, avg_loss_separate, avg_loss_diversity, avg_loss_margin, total_loss))
    log_train('Time: Epoch {:.2f}s | Total {:.2f}s | ETA {}{}'.format(epoch_elapsed, total_elapsed, eta_str, gpu_mem))
    log_train('----------------------------------------')

    if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
        ckpt_path = os.path.join(log_dir, f'ckpt_E{epoch+1}.pth')
        torch.save({
            'epoch': epoch + 1,
            'model': model,
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'm_items': m_items,
        }, ckpt_path)
        log_train(f'Checkpoint saved: E{epoch+1}')

print('Training is finished')
torch.save(model, os.path.join(log_dir, 'model.pth'))
torch.save(m_items, os.path.join(log_dir, 'keys.pt'))
torch.save({
    'epoch': args.epochs,
    'model': model,
    'optimizer': optimizer.state_dict(),
    'scheduler': scheduler.state_dict(),
    'm_items': m_items,
}, os.path.join(log_dir, 'ckpt_final.pth'))
    
sys.stdout = orig_stdout
f.close()
print("Model training completed successfully. View the model in /exp")
