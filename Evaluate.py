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
from model.final_future_prediction_with_memory_spatial_sumonly_weight_ranking_top1 import *
from model.Reconstruction import *
from sklearn.metrics import roc_auc_score
from utils import *
import random
import glob

import argparse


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


def build_flow_input(imgs, frame_channels, t_length):
    past_frames = t_length - 1
    past_channels = frame_channels * past_frames
    past_rgb = imgs[:, :past_channels]
    batch_size, _, height, width = past_rgb.size()
    device = imgs.device

    frames = past_rgb.contiguous().view(batch_size, past_frames, frame_channels, height, width)
    frames_cpu = frames.detach().cpu().numpy()

    flow_channels_list = []
    for i in range(past_frames - 1):
        flow_batch = np.zeros((batch_size, 2, height, width), dtype=np.float32)
        for b in range(batch_size):
            prev_np = frames_cpu[b, i].transpose(1, 2, 0)
            next_np = frames_cpu[b, i + 1].transpose(1, 2, 0)
            prev_uint8 = ((prev_np + 1) * 127.5).clip(0, 255).astype(np.uint8)
            next_uint8 = ((next_np + 1) * 127.5).clip(0, 255).astype(np.uint8)
            prev_gray = cv2.cvtColor(prev_uint8, cv2.COLOR_BGR2GRAY)
            next_gray = cv2.cvtColor(next_uint8, cv2.COLOR_BGR2GRAY)
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, next_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            flow = flow.astype(np.float32) / 127.5
            flow_batch[b] = flow.transpose(2, 0, 1)
        flow_channels_list.append(torch.from_numpy(flow_batch).to(device))

    return torch.cat(flow_channels_list, dim=1)


def deep_clone_memory_items(m_items):
    if isinstance(m_items, list):
        return [deep_clone_memory_items(item) for item in m_items]
    return m_items.clone()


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
parser.add_argument('--h', type=int, default=256, help='height of input images')
parser.add_argument('--w', type=int, default=256, help='width of input images')
parser.add_argument('--c', type=int, default=3, help='channel of input images')
parser.add_argument('--method', type=str, default='pred', help='The target task for anoamly detection')
parser.add_argument('--input_mode', type=str, default='rgb', choices=['rgb', 'rgb_diff', 'rgb_motion'], help='prediction input representation')
parser.add_argument('--t_length', type=int, default=5, help='length of the frame sequences')
parser.add_argument('--fdim', type=int, default=512, help='channel dimension of the features')
parser.add_argument('--mdim', type=int, default=512, help='channel dimension of the memory items')
parser.add_argument('--msize', type=int, default=10, help='number of the memory items')
parser.add_argument('--alpha', type=float, default=0.6, help='weight for the anomality score')
parser.add_argument('--th', type=float, default=0.01, help='threshold for test updating')
parser.add_argument('--num_workers', type=int, default=2, help='number of workers for the train loader')
parser.add_argument('--num_workers_test', type=int, default=1, help='number of workers for the test loader')
parser.add_argument('--dataset_type', type=str, default='ped2', help='type of dataset: ped2, avenue, shanghai')
parser.add_argument('--dataset_path', type=str, default='./dataset', help='directory of data')
parser.add_argument('--model_dir', type=str, help='directory of model')
parser.add_argument('--m_items_dir', type=str, help='directory of model')

args = parser.parse_args()

if args.method != 'pred' and args.input_mode != 'rgb':
    raise ValueError('motion input modes are only supported with --method pred')

past_frames = args.t_length - 1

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

test_folder = args.dataset_path+"/"+args.dataset_type+"/testing/frames"

# Loading dataset
test_dataset = DataLoader(test_folder, transforms.Compose([
             transforms.ToTensor(),            
             ]), resize_height=args.h, resize_width=args.w, time_step=args.t_length-1)

test_size = len(test_dataset)

test_batch = data.DataLoader(test_dataset, batch_size = args.test_batch_size, 
                             shuffle=False, num_workers=args.num_workers_test, drop_last=False)

loss_func_mse = nn.MSELoss(reduction='none')

# Loading the trained model
model = torch.load(args.model_dir)
model.cuda()
m_items = torch.load(args.m_items_dir)
memory_mode = getattr(model, 'memory_mode', 'single')
print(f'Loaded model: memory_mode={memory_mode}')
if memory_mode == 'rgb_flow' and args.input_mode != 'rgb':
    raise ValueError('rgb_flow model requires --input_mode rgb')
if args.method == 'pred':
    input_channels = get_prediction_input_channels(args.c, args.t_length, args.input_mode)
    motion_input_channels = get_prediction_motion_channels(args.c, args.t_length, args.input_mode)
    model_input_channels = model.encoder.moduleConv1[0].in_channels
    if model_input_channels != input_channels:
        raise ValueError('Loaded model expects {} input channels, but {} mode provides {}'.format(model_input_channels, args.input_mode, input_channels))
    model_uses_motion = getattr(model, 'use_motion_branch', False)
    if args.input_mode == 'rgb_motion':
        if not model_uses_motion:
            raise ValueError('Loaded model does not contain the rgb_motion branch')
        model_motion_channels = model.motion_encoder.moduleConv1[0].in_channels
        if model_motion_channels != motion_input_channels:
            raise ValueError('Loaded motion branch expects {} input channels, but rgb_motion mode provides {}'.format(model_motion_channels, motion_input_channels))
    elif model_uses_motion:
        raise ValueError('Loaded model contains the rgb_motion branch; evaluate it with --input_mode rgb_motion')
labels = np.load('./data/frame_labels_'+args.dataset_type+'.npy')

videos = OrderedDict()
videos_list = sorted(glob.glob(os.path.join(test_folder, '*')))
for video in videos_list:
    video_name = video.split('/')[-1]
    videos[video_name] = {}
    videos[video_name]['path'] = video
    videos[video_name]['frame'] = glob.glob(os.path.join(video, '*.jpg'))
    videos[video_name]['frame'].sort()
    videos[video_name]['length'] = len(videos[video_name]['frame'])

labels_list = []
label_length = 0
psnr_list = {}
feature_distance_list = {}

print('Evaluation of', args.dataset_type)

# Setting for video anomaly detection
for video in sorted(videos_list):
    video_name = video.split('/')[-1]
    if args.method == 'pred':
        labels_list = np.append(labels_list, labels[0][past_frames+label_length:videos[video_name]['length']+label_length])
    else:
        labels_list = np.append(labels_list, labels[0][label_length:videos[video_name]['length']+label_length])
    label_length += videos[video_name]['length']
    psnr_list[video_name] = []
    feature_distance_list[video_name] = []

label_length = 0
video_num = 0
label_length += videos[videos_list[video_num].split('/')[-1]]['length']
m_items_test = deep_clone_memory_items(m_items)

model.eval()

for k,(imgs) in enumerate(test_batch):
    
    if args.method == 'pred':
        if k == label_length-past_frames*(video_num+1):
            video_num += 1
            label_length += videos[videos_list[video_num].split('/')[-1]]['length']
    else:
        if k == label_length:
            video_num += 1
            label_length += videos[videos_list[video_num].split('/')[-1]]['length']

    imgs = Variable(imgs).cuda()
    
    if args.method == 'pred':
        model_input = build_prediction_input(imgs, args.c, args.t_length, args.input_mode)
        motion_input = build_motion_input(imgs, args.c, args.t_length) if args.input_mode == 'rgb_motion' else None
        if memory_mode == 'rgb_flow':
            motion_input = build_flow_input(imgs, args.c, args.t_length)
        target_start = args.c * past_frames
        target = imgs[:, target_start:]
        outputs, feas, updated_feas, m_items_test, softmax_score_query, softmax_score_memory, _, _, _, compactness_loss = model.forward(model_input, m_items_test, False, motion_input)
        mse_imgs = torch.mean(loss_func_mse((outputs[0]+1)/2, (target[0]+1)/2)).item()
        mse_feas = compactness_loss.item()

        # Calculating the threshold for updating at the test time
        point_sc = point_score(outputs, target)
    
    else:
        outputs, feas, updated_feas, m_items_test, softmax_score_query, softmax_score_memory, compactness_loss = model.forward(imgs, m_items_test, False)
        mse_imgs = torch.mean(loss_func_mse((outputs[0]+1)/2, (imgs[0]+1)/2)).item()
        mse_feas = compactness_loss.item()

        # Calculating the threshold for updating at the test time
        point_sc = point_score(outputs, imgs)

    if  point_sc < args.th:
        if args.method == 'pred' and hasattr(model, 'update_memory'):
            m_items_test = model.update_memory(feas, m_items_test, False)
        else:
            query = F.normalize(feas, dim=1)
            query = query.permute(0,2,3,1)
            m_items_test = model.memory.update(query, m_items_test, False)

    psnr_list[videos_list[video_num].split('/')[-1]].append(psnr(mse_imgs))
    feature_distance_list[videos_list[video_num].split('/')[-1]].append(mse_feas)


# Measuring the abnormality score and the AUC
anomaly_score_total_list = []
for video in sorted(videos_list):
    video_name = video.split('/')[-1]
    anomaly_score_total_list += score_sum(anomaly_score_list(psnr_list[video_name]), 
                                     anomaly_score_list_inv(feature_distance_list[video_name]), args.alpha)

anomaly_score_total_list = np.asarray(anomaly_score_total_list)

accuracy = AUC(anomaly_score_total_list, np.expand_dims(1-labels_list, 0))

print('The result of ', args.dataset_type)
print('AUC: ', accuracy*100, '%')
