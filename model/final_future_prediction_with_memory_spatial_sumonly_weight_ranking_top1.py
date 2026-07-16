import numpy as np
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from .memory_final_spatial_sumonly_weight_ranking_top1 import *

class Encoder(torch.nn.Module):
    def __init__(self, t_length = 5, n_channel =3, input_channels = None):
        super(Encoder, self).__init__()
        
        def Basic(intInput, intOutput):
            return torch.nn.Sequential(
                torch.nn.Conv2d(in_channels=intInput, out_channels=intOutput, kernel_size=3, stride=1, padding=1),
                torch.nn.BatchNorm2d(intOutput),
                torch.nn.ReLU(inplace=False),
                torch.nn.Conv2d(in_channels=intOutput, out_channels=intOutput, kernel_size=3, stride=1, padding=1),
                torch.nn.BatchNorm2d(intOutput),
                torch.nn.ReLU(inplace=False)
            )
        
        def Basic_(intInput, intOutput):
            return torch.nn.Sequential(
                torch.nn.Conv2d(in_channels=intInput, out_channels=intOutput, kernel_size=3, stride=1, padding=1),
                torch.nn.BatchNorm2d(intOutput),
                torch.nn.ReLU(inplace=False),
                torch.nn.Conv2d(in_channels=intOutput, out_channels=intOutput, kernel_size=3, stride=1, padding=1),
            )
        
        if input_channels is None:
            input_channels = n_channel*(t_length-1)

        self.moduleConv1 = Basic(input_channels, 64)
        self.modulePool1 = torch.nn.MaxPool2d(kernel_size=2, stride=2)

        self.moduleConv2 = Basic(64, 128)
        self.modulePool2 = torch.nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.moduleConv3 = Basic(128, 256)
        self.modulePool3 = torch.nn.MaxPool2d(kernel_size=2, stride=2)

        self.moduleConv4 = Basic_(256, 512)
        self.moduleBatchNorm = torch.nn.BatchNorm2d(512)
        self.moduleReLU = torch.nn.ReLU(inplace=False)
        
    def forward(self, x):

        tensorConv1 = self.moduleConv1(x)
        tensorPool1 = self.modulePool1(tensorConv1)

        tensorConv2 = self.moduleConv2(tensorPool1)
        tensorPool2 = self.modulePool2(tensorConv2)

        tensorConv3 = self.moduleConv3(tensorPool2)
        tensorPool3 = self.modulePool3(tensorConv3)

        tensorConv4 = self.moduleConv4(tensorPool3)
        
        return tensorConv4, tensorConv1, tensorConv2, tensorConv3


class Decoder(torch.nn.Module):
    def __init__(self, t_length = 5, n_channel =3):
        super(Decoder, self).__init__()
        
        def Basic(intInput, intOutput):
            return torch.nn.Sequential(
                torch.nn.Conv2d(in_channels=intInput, out_channels=intOutput, kernel_size=3, stride=1, padding=1),
                torch.nn.BatchNorm2d(intOutput),
                torch.nn.ReLU(inplace=False),
                torch.nn.Conv2d(in_channels=intOutput, out_channels=intOutput, kernel_size=3, stride=1, padding=1),
                torch.nn.BatchNorm2d(intOutput),
                torch.nn.ReLU(inplace=False)
            )
                
        
        def Gen(intInput, intOutput, nc):
            return torch.nn.Sequential(
                torch.nn.Conv2d(in_channels=intInput, out_channels=nc, kernel_size=3, stride=1, padding=1),
                torch.nn.BatchNorm2d(nc),
                torch.nn.ReLU(inplace=False),
                torch.nn.Conv2d(in_channels=nc, out_channels=nc, kernel_size=3, stride=1, padding=1),
                torch.nn.BatchNorm2d(nc),
                torch.nn.ReLU(inplace=False),
                torch.nn.Conv2d(in_channels=nc, out_channels=intOutput, kernel_size=3, stride=1, padding=1),
                torch.nn.Tanh()
            )
        
        def Upsample(nc, intOutput):
            return torch.nn.Sequential(
                torch.nn.ConvTranspose2d(in_channels = nc, out_channels=intOutput, kernel_size = 3, stride = 2, padding = 1, output_padding = 1),
                torch.nn.BatchNorm2d(intOutput),
                torch.nn.ReLU(inplace=False)
            )
      
        self.moduleConv = Basic(1024, 512)
        self.moduleUpsample4 = Upsample(512, 256)

        self.moduleDeconv3 = Basic(512, 256)
        self.moduleUpsample3 = Upsample(256, 128)

        self.moduleDeconv2 = Basic(256, 128)
        self.moduleUpsample2 = Upsample(128, 64)

        self.moduleDeconv1 = Gen(128,n_channel,64)
        
        
        
    def forward(self, x, skip1, skip2, skip3):
        
        tensorConv = self.moduleConv(x)

        tensorUpsample4 = self.moduleUpsample4(tensorConv)
        cat4 = torch.cat((skip3, tensorUpsample4), dim = 1)
        
        tensorDeconv3 = self.moduleDeconv3(cat4)
        tensorUpsample3 = self.moduleUpsample3(tensorDeconv3)
        cat3 = torch.cat((skip2, tensorUpsample3), dim = 1)
        
        tensorDeconv2 = self.moduleDeconv2(cat3)
        tensorUpsample2 = self.moduleUpsample2(tensorDeconv2)
        cat2 = torch.cat((skip1, tensorUpsample2), dim = 1)
        
        output = self.moduleDeconv1(cat2)
                
        return output


class MultiScaleBottleneck(nn.Module):
    def __init__(self, feat_dim=512, reduction=4):
        super().__init__()
        branch_dim = feat_dim // reduction
        self.branch1x1 = nn.Sequential(
            nn.Conv2d(feat_dim, branch_dim, kernel_size=1),
            nn.BatchNorm2d(branch_dim),
            nn.ReLU(inplace=False)
        )
        self.branch3x3 = nn.Sequential(
            nn.Conv2d(feat_dim, branch_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(branch_dim),
            nn.ReLU(inplace=False)
        )
        self.branch_dilated = nn.Sequential(
            nn.Conv2d(feat_dim, branch_dim, kernel_size=3, stride=1, padding=2, dilation=2),
            nn.BatchNorm2d(branch_dim),
            nn.ReLU(inplace=False)
        )
        fused_dim = branch_dim * reduction
        self.fusion = nn.Sequential(
            nn.Conv2d(fused_dim, feat_dim, kernel_size=1),
            nn.BatchNorm2d(feat_dim),
            nn.ReLU(inplace=False)
        )

    def forward(self, x):
        b1 = self.branch1x1(x)
        b2 = self.branch3x3(x)
        b3 = self.branch_dilated(x)
        b4 = x[:, :b1.size(1), :, :]
        return self.fusion(torch.cat([b1, b2, b3, b4], dim=1))


class MultiScaleFusion(nn.Module):
    def __init__(self, feat_dim=512, proj_channels=(16, 16, 32)):
        super().__init__()
        self.proj1 = nn.Sequential(
            nn.AdaptiveAvgPool2d(32),
            nn.Conv2d(64, proj_channels[0], kernel_size=1),
            nn.BatchNorm2d(proj_channels[0]),
            nn.ReLU(inplace=False)
        )
        self.proj2 = nn.Sequential(
            nn.AdaptiveAvgPool2d(32),
            nn.Conv2d(128, proj_channels[1], kernel_size=1),
            nn.BatchNorm2d(proj_channels[1]),
            nn.ReLU(inplace=False)
        )
        self.proj3 = nn.Sequential(
            nn.AdaptiveAvgPool2d(32),
            nn.Conv2d(256, proj_channels[2], kernel_size=1),
            nn.BatchNorm2d(proj_channels[2]),
            nn.ReLU(inplace=False)
        )
        total_proj = sum(proj_channels)
        self.fusion = nn.Sequential(
            nn.Conv2d(feat_dim + total_proj, feat_dim, kernel_size=1),
            nn.BatchNorm2d(feat_dim),
            nn.ReLU(inplace=False)
        )

    def forward(self, fea, skip1, skip2, skip3):
        ms = torch.cat([self.proj1(skip1), self.proj2(skip2), self.proj3(skip3)], dim=1)
        return self.fusion(torch.cat([fea, ms], dim=1))


class convAE(torch.nn.Module):
    def __init__(self, n_channel=3, t_length=5, memory_size=10, feature_dim=512, key_dim=512,
                 temp_update=0.1, temp_gather=0.1, input_channels=None,
                 memory_mode='single', num_memories=2,
                 use_multiscale=False, use_multiscale_bottleneck=False,
                 topk=None, loss_diversity=0.0,
                 use_margin=False, margin=0.1):
        super(convAE, self).__init__()

        self.encoder = Encoder(t_length, n_channel, input_channels)
        self.decoder = Decoder(t_length, n_channel)

        self.memory_mode = memory_mode
        self.num_memories = num_memories
        self.use_multiscale = use_multiscale
        self.use_multiscale_bottleneck = use_multiscale_bottleneck
        self.topk = topk
        self.loss_diversity = loss_diversity
        self.use_margin = use_margin
        self.margin = margin

        if use_multiscale:
            self.multiscale_fusion = MultiScaleFusion(feature_dim)
        if use_multiscale_bottleneck:
            self.multiscale_bottleneck = MultiScaleBottleneck(feature_dim)

        if memory_mode == 'multi':
            if feature_dim % num_memories != 0:
                raise ValueError('feature_dim ({}) must be divisible by num_memories ({})'.format(feature_dim, num_memories))
            sub_dim = feature_dim // num_memories
            self.memory = None
            self.memories = nn.ModuleList([
                Memory(memory_size, sub_dim, sub_dim, temp_update, temp_gather,
                       topk, use_margin, margin)
                for _ in range(num_memories)
            ])
        else:
            self.memory = Memory(memory_size, feature_dim, key_dim, temp_update, temp_gather,
                                 topk, use_margin, margin)
            self.memories = None


    def _memory_forward(self, fea, keys, train):
        if self.memory_mode == 'multi':
            fea_splits = torch.chunk(fea, self.num_memories, dim=1)
            memory_outputs = []
            updated_keys_list = []
            sep_losses = []
            comp_losses = []
            div_losses = []
            margin_losses = []

            for i, split in enumerate(fea_splits):
                result = self.memories[i](split, keys[i], train)
                if train:
                    updated_fea_split, updated_k, _, _, sep, comp, margin = result
                    sep_losses.append(sep.unsqueeze(0))
                    margin_losses.append(margin.unsqueeze(0))
                else:
                    updated_fea_split, updated_k, _, _, _, _, _, comp = result
                memory_outputs.append(updated_fea_split)
                updated_keys_list.append(updated_k)
                comp_losses.append(comp.unsqueeze(0))
                if train and self.loss_diversity > 0:
                    div_losses.append(self.memories[i].diversity_loss(keys[i]).unsqueeze(0))

            updated_fea = torch.cat(memory_outputs, dim=1)
            keys = updated_keys_list
            compactness_loss = torch.cat(comp_losses).mean()

            if train:
                separateness_loss = torch.cat(sep_losses).mean()
                margin_loss = torch.cat(margin_losses).mean()
                if self.loss_diversity > 0 and div_losses:
                    diversity_loss = torch.cat(div_losses).mean()
                else:
                    diversity_loss = torch.zeros_like(separateness_loss)
                return updated_fea, keys, separateness_loss, compactness_loss, diversity_loss, margin_loss
            else:
                return updated_fea, keys, compactness_loss

        result = self.memory(fea, keys, train)
        if train:
            updated_fea, keys, _, _, separateness_loss, compactness_loss, margin_loss = result
            diversity_loss = torch.tensor(0.0, device=fea.device)
            return updated_fea, keys, separateness_loss, compactness_loss, diversity_loss, margin_loss
        else:
            updated_fea, keys, _, _, query_re, top1_keys, keys_ind, compactness_loss = result
            return updated_fea, keys, query_re, top1_keys, keys_ind, compactness_loss


    def update_memory(self, fea, keys, train=False):
        if self.memory_mode == 'multi':
            fea_splits = torch.chunk(fea, self.num_memories, dim=1)
            updated_keys = []
            for i, split in enumerate(fea_splits):
                query = F.normalize(split, dim=1)
                query = query.permute(0, 2, 3, 1)
                updated_keys.append(self.memories[i].update(query, keys[i], train))
            return updated_keys
        else:
            query = F.normalize(fea, dim=1)
            query = query.permute(0, 2, 3, 1)
            return self.memory.update(query, keys, train)


    def forward(self, x, keys, train=True):

        fea, skip1, skip2, skip3 = self.encoder(x)

        if getattr(self, 'use_multiscale', False):
            fea = self.multiscale_fusion(fea, skip1, skip2, skip3)

        if getattr(self, 'use_multiscale_bottleneck', False):
            fea = self.multiscale_bottleneck(fea)

        if train:
            updated_fea, keys, separateness_loss, compactness_loss, diversity_loss, margin_loss = self._memory_forward(fea, keys, train)
            output = self.decoder(updated_fea, skip1, skip2, skip3)
            return output, fea, updated_fea, keys, separateness_loss, compactness_loss, diversity_loss, margin_loss

        else:
            if self.memory_mode == 'multi':
                updated_fea, keys, compactness_loss = self._memory_forward(fea, keys, train)
                query_re, top1_keys, keys_ind = None, None, None
            else:
                updated_fea, keys, query_re, top1_keys, keys_ind, compactness_loss = self._memory_forward(fea, keys, train)

            output = self.decoder(updated_fea, skip1, skip2, skip3)
            return output, fea, updated_fea, keys, query_re, top1_keys, keys_ind, compactness_loss
