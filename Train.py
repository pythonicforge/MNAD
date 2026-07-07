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


def get_prediction_input_channels(frame_channels, t_length, input_mode):
    past_frames = t_length - 1
    if past_frames < 1:
        raise ValueError('Prediction requires --t_length >= 2')

    input_channels = frame_channels * past_frames
    if input_mode == 'rgb_diff':
        if past_frames < 2:
            raise ValueError('rgb_diff prediction requires at least 2 past frames')
        input_channels += frame_channels * (past_frames - 1)

    return input_channels


def get_prediction_motion_channels(frame_channels, t_length, input_mode):
    if input_mode != 'rgb_motion':
        return None

    past_frames = t_length - 1
    if past_frames < 2:
        raise ValueError('rgb_motion prediction requires at least 2 past frames')

    return frame_channels * (past_frames - 1)


def build_prediction_input(imgs, frame_channels, t_length, input_mode):
    past_frames = t_length - 1
    past_channels = frame_channels * past_frames
    past_rgb = imgs[:, :past_channels]

    if input_mode in ['rgb', 'rgb_motion']:
        return past_rgb

    batch_size, _, height, width = past_rgb.size()
    past_rgb_by_frame = past_rgb.contiguous().view(batch_size, past_frames, frame_channels, height, width)
    frame_diffs = past_rgb_by_frame[:, 1:] - past_rgb_by_frame[:, :-1]
    frame_diffs = frame_diffs.contiguous().view(batch_size, frame_channels * (past_frames - 1), height, width)

    return torch.cat((past_rgb, frame_diffs), dim=1)


def build_motion_input(imgs, frame_channels, t_length):
    past_frames = t_length - 1
    past_channels = frame_channels * past_frames
    past_rgb = imgs[:, :past_channels]
    batch_size, _, height, width = past_rgb.size()
    past_rgb_by_frame = past_rgb.contiguous().view(batch_size, past_frames, frame_channels, height, width)
    frame_diffs = past_rgb_by_frame[:, 1:] - past_rgb_by_frame[:, :-1]

    return frame_diffs.contiguous().view(batch_size, frame_channels * (past_frames - 1), height, width)


parser = argparse.ArgumentParser(description="MNAD")
parser.add_argument('--gpus', nargs='+', type=str, help='gpus')
parser.add_argument('--batch_size', type=int, default=4, help='batch size for training')
parser.add_argument('--test_batch_size', type=int, default=1, help='batch size for test')
parser.add_argument('--epochs', type=int, default=60, help='number of epochs for training')
parser.add_argument('--loss_compact', type=float, default=0.1, help='weight of the feature compactness loss')
parser.add_argument('--loss_separate', type=float, default=0.1, help='weight of the feature separateness loss')
parser.add_argument('--h', type=int, default=256, help='height of input images')
parser.add_argument('--w', type=int, default=256, help='width of input images')
parser.add_argument('--c', type=int, default=3, help='channel of input images')
parser.add_argument('--lr', type=float, default=2e-4, help='initial learning rate')
parser.add_argument('--method', type=str, default='pred', help='The target task for anoamly detection')
parser.add_argument('--input_mode', type=str, default='rgb', choices=['rgb', 'rgb_diff', 'rgb_motion'], help='prediction input representation')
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

args = parser.parse_args()

if args.method != 'pred' and args.input_mode != 'rgb':
    raise ValueError('motion input modes are only supported with --method pred')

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

torch.backends.cudnn.enabled = True # make sure to use cudnn for computational performance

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
    input_channels = get_prediction_input_channels(args.c, args.t_length, args.input_mode)
    motion_input_channels = get_prediction_motion_channels(args.c, args.t_length, args.input_mode)
    model = convAE(args.c, args.t_length, args.msize, args.fdim, args.mdim, input_channels=input_channels, motion_input_channels=motion_input_channels, memory_mode=args.memory_mode, num_memories=args.num_memories)
else:
    from model.Reconstruction import *
    model = convAE(args.c, memory_size = args.msize, feature_dim = args.fdim, key_dim = args.mdim)
params_encoder =  list(model.encoder.parameters()) 
params_decoder = list(model.decoder.parameters())
params = params_encoder + params_decoder
if args.method == 'pred' and getattr(model, 'use_motion_branch', False):
    params += list(model.motion_encoder.parameters())
    params += list(model.bottleneck_fusion.parameters())
optimizer = torch.optim.Adam(params, lr = args.lr)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max =args.epochs)
model.cuda()
print("Model setting completed successfully.")

print("Model training started successfully. Check logs in /exp")
# Report the training process
log_dir = os.path.join('./exp', args.dataset_type, args.method, args.exp_dir)
if not os.path.exists(log_dir):
    os.makedirs(log_dir)
orig_stdout = sys.stdout
f = open(os.path.join(log_dir, 'log.txt'),'w')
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
training_start = time.time()

for epoch in range(args.epochs):
    labels_list = []
    model.train()
    
    epoch_start = time.time()
    epoch_loss_pixel = 0
    epoch_loss_compact = 0
    epoch_loss_separate = 0
    epoch_batches = 0
    for j,(imgs) in enumerate(train_batch):
        
        imgs = Variable(imgs).cuda()
        
        if args.method == 'pred':
            model_input = build_prediction_input(imgs, args.c, args.t_length, args.input_mode)
            motion_input = build_motion_input(imgs, args.c, args.t_length) if args.input_mode == 'rgb_motion' else None
            outputs, _, _, m_items, softmax_score_query, softmax_score_memory, separateness_loss, compactness_loss = model.forward(model_input, m_items, True, motion_input)
        
        else:
            outputs, _, _, m_items, softmax_score_query, softmax_score_memory, separateness_loss, compactness_loss = model.forward(imgs, m_items, True)
        
        
        optimizer.zero_grad()
        if args.method == 'pred':
            target_start = args.c * (args.t_length - 1)
            loss_pixel = torch.mean(loss_func_mse(outputs, imgs[:, target_start:]))
        else:
            loss_pixel = torch.mean(loss_func_mse(outputs, imgs))
            
        loss = loss_pixel + args.loss_compact * compactness_loss + args.loss_separate * separateness_loss
        loss.backward(retain_graph=True)
        optimizer.step()
        epoch_loss_pixel += loss_pixel.item()
        epoch_loss_compact += compactness_loss.item()
        epoch_loss_separate += separateness_loss.item()
        epoch_batches += 1
        
    scheduler.step()
    epoch_elapsed = time.time() - epoch_start
    total_elapsed = time.time() - training_start
    avg_loss_pixel = epoch_loss_pixel / epoch_batches
    avg_loss_compact = epoch_loss_compact / epoch_batches
    avg_loss_separate = epoch_loss_separate / epoch_batches
    
    log_train('----------------------------------------')
    log_train('Epoch: {} / {} | Input mode: {}'.format(epoch+1, args.epochs, args.input_mode))
    if args.method == 'pred':
        log_train('Loss: Prediction {:.6f}/ Compactness {:.6f}/ Separateness {:.6f}'.format(avg_loss_pixel, avg_loss_compact, avg_loss_separate))
    else:
        log_train('Loss: Reconstruction {:.6f}/ Compactness {:.6f}/ Separateness {:.6f}'.format(avg_loss_pixel, avg_loss_compact, avg_loss_separate))
    log_train('Time: Epoch {:.2f}s / Total {:.2f}s'.format(epoch_elapsed, total_elapsed))
    print('Memory_items:')
    print(m_items)
    log_train('----------------------------------------')
    
print('Training is finished')
# Save the model and the memory items
torch.save(model, os.path.join(log_dir, 'model.pth'))
torch.save(m_items, os.path.join(log_dir, 'keys.pt'))
    
sys.stdout = orig_stdout
f.close()
print("Model training completed successfully. View the model in /exp");
