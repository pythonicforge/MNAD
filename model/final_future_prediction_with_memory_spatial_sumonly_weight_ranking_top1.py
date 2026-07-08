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


class FlowEncoder(torch.nn.Module):
    def __init__(self, flow_channels=6, flow_dim=256):
        super(FlowEncoder, self).__init__()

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

        self.moduleConv1 = Basic(flow_channels, 32)
        self.modulePool1 = torch.nn.MaxPool2d(kernel_size=2, stride=2)

        self.moduleConv2 = Basic(32, 64)
        self.modulePool2 = torch.nn.MaxPool2d(kernel_size=2, stride=2)

        self.moduleConv3 = Basic(64, 128)
        self.modulePool3 = torch.nn.MaxPool2d(kernel_size=2, stride=2)

        self.moduleConv4 = Basic_(128, flow_dim)
        self.moduleBatchNorm = torch.nn.BatchNorm2d(flow_dim)
        self.moduleReLU = torch.nn.ReLU(inplace=False)

    def forward(self, x):
        tensorConv1 = self.moduleConv1(x)
        tensorPool1 = self.modulePool1(tensorConv1)

        tensorConv2 = self.moduleConv2(tensorPool1)
        tensorPool2 = self.modulePool2(tensorConv2)

        tensorConv3 = self.moduleConv3(tensorPool2)
        tensorPool3 = self.modulePool3(tensorConv3)

        tensorConv4 = self.moduleConv4(tensorPool3)

        return self.moduleReLU(self.moduleBatchNorm(tensorConv4))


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
    


class convAE(torch.nn.Module):
    def __init__(self, n_channel =3,  t_length = 5, memory_size = 10, feature_dim = 512, key_dim = 512, temp_update = 0.1, temp_gather=0.1, input_channels = None, motion_input_channels = None, memory_mode='single', num_memories=2, aux_temporal=False, flow_dim=256):
        super(convAE, self).__init__()

        self.encoder = Encoder(t_length, n_channel, input_channels)
        self.use_motion_branch = motion_input_channels is not None
        if self.use_motion_branch:
            self.motion_encoder = Encoder(t_length, n_channel, motion_input_channels)
            self.bottleneck_fusion = torch.nn.Sequential(
                torch.nn.Conv2d(in_channels=1024, out_channels=512, kernel_size=1, stride=1, padding=0),
                torch.nn.BatchNorm2d(512),
                torch.nn.ReLU(inplace=False)
            )
        self.decoder = Decoder(t_length, n_channel)

        self.memory_mode = memory_mode
        self.num_memories = num_memories
        self.feature_dim = feature_dim
        self.flow_dim = flow_dim
        self.use_temporal = aux_temporal and memory_mode not in ('modality', 'rgb_flow')
        if self.use_temporal:
            self.temporal_shared = torch.nn.Sequential(
                torch.nn.AdaptiveAvgPool2d(1),
                torch.nn.Flatten(),
                torch.nn.Linear(feature_dim, 128),
                torch.nn.ReLU(inplace=False)
            )
            self.temporal_order_head = torch.nn.Linear(128, 1)
            self.temporal_drop_head = torch.nn.Linear(128, 5)

        if memory_mode == 'multi':
            if feature_dim % num_memories != 0:
                raise ValueError('feature_dim ({}) must be divisible by num_memories ({})'.format(feature_dim, num_memories))
            sub_dim = feature_dim // num_memories
            self.memory = None
            self.memories = nn.ModuleList([
                Memory(memory_size, sub_dim, sub_dim, temp_update, temp_gather)
                for _ in range(num_memories)
            ])
        elif memory_mode == 'modality':
            self.memory = None
            self.memories = None
            self.memory_rgb = Memory(memory_size, feature_dim, key_dim, temp_update, temp_gather)
            self.memory_motion = Memory(memory_size, feature_dim, key_dim, temp_update, temp_gather)
            self.modality_fusion = torch.nn.Sequential(
                torch.nn.Conv2d(in_channels=2048, out_channels=1024, kernel_size=1, stride=1, padding=0),
                torch.nn.BatchNorm2d(1024),
                torch.nn.ReLU(inplace=False)
            )
        elif memory_mode == 'rgb_flow':
            self.memory = None
            self.memories = None
            if feature_dim % num_memories != 0:
                raise ValueError('feature_dim ({}) must be divisible by num_memories ({})'.format(feature_dim, num_memories))
            sub_dim = feature_dim // num_memories
            self.rgb_memories = nn.ModuleList([
                Memory(memory_size, sub_dim, sub_dim, temp_update, temp_gather)
                for _ in range(num_memories)
            ])
            self.flow_encoder = FlowEncoder(flow_channels=6, flow_dim=flow_dim)
            self.flow_memory = Memory(memory_size, flow_dim, flow_dim, temp_update, temp_gather)
            self.flow_fusion = torch.nn.Sequential(
                torch.nn.Conv2d(in_channels=1024 + 2*flow_dim, out_channels=1024, kernel_size=1, stride=1, padding=0),
                torch.nn.BatchNorm2d(1024),
                torch.nn.ReLU(inplace=False)
            )
        else:
            self.memory = Memory(memory_size, feature_dim, key_dim, temp_update, temp_gather)
            self.memories = None


    def _memory_forward(self, fea, keys, train):
        if self.memory_mode == 'multi':
            fea_splits = torch.chunk(fea, self.num_memories, dim=1)
            memory_outputs = []
            updated_keys_list = []
            sep_losses = []
            comp_losses = []

            for i, split in enumerate(fea_splits):
                result = self.memories[i](split, keys[i], train)
                if train:
                    updated_fea_split, updated_k, _, _, sep, comp = result
                    sep_losses.append(sep.unsqueeze(0))
                else:
                    updated_fea_split, updated_k, _, _, _, _, _, comp = result
                memory_outputs.append(updated_fea_split)
                updated_keys_list.append(updated_k)
                comp_losses.append(comp.unsqueeze(0))

            updated_fea = torch.cat(memory_outputs, dim=1)
            keys = updated_keys_list
            compactness_loss = torch.cat(comp_losses).mean()

            if train:
                separateness_loss = torch.cat(sep_losses).mean()
                return updated_fea, keys, None, None, separateness_loss, compactness_loss
            else:
                return updated_fea, keys, None, None, None, None, None, compactness_loss

        return self.memory(fea, keys, train)


    def update_memory(self, fea, keys, train=False):
        if self.memory_mode == 'modality':
            rgb_fea, motion_fea = torch.chunk(fea, 2, dim=1)
            query_rgb = F.normalize(rgb_fea, dim=1).permute(0, 2, 3, 1)
            query_mot = F.normalize(motion_fea, dim=1).permute(0, 2, 3, 1)
            k_rgb = self.memory_rgb.update(query_rgb, keys[0], train)
            k_mot = self.memory_motion.update(query_mot, keys[1], train)
            return [k_rgb, k_mot]
        elif self.memory_mode == 'rgb_flow':
            rgb_fea = fea[:, :self.feature_dim]
            flow_fea = fea[:, self.feature_dim:]
            keys_rgb, keys_flow = keys[0], keys[1]
            fea_splits = torch.chunk(rgb_fea, self.num_memories, dim=1)
            updated_keys_rgb = []
            for i, split in enumerate(fea_splits):
                query = F.normalize(split, dim=1).permute(0, 2, 3, 1)
                updated_keys_rgb.append(self.rgb_memories[i].update(query, keys_rgb[i], train))
            query = F.normalize(flow_fea, dim=1).permute(0, 2, 3, 1)
            updated_keys_flow = self.flow_memory.update(query, keys_flow, train)
            return [updated_keys_rgb, updated_keys_flow]
        elif self.memory_mode == 'multi':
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


    def forward(self, x, keys, train=True, motion=None):

        if self.memory_mode == 'modality':
            if motion is None:
                raise ValueError('motion input is required when memory_mode=modality')
            rgb_fea, skip1, skip2, skip3 = self.encoder(x)
            motion_fea, _, _, _ = self.motion_encoder(motion)

            if train:
                rgb_updated, keys[0], _, _, sep_rgb, comp_rgb = self.memory_rgb(rgb_fea, keys[0], train)
                mot_updated, keys[1], _, _, sep_mot, comp_mot = self.memory_motion(motion_fea, keys[1], train)
                separateness_loss = (sep_rgb + sep_mot) / 2
                compactness_loss = (comp_rgb + comp_mot) / 2
            else:
                rgb_updated, keys[0], _, _, _, _, _, comp_rgb = self.memory_rgb(rgb_fea, keys[0], train)
                mot_updated, keys[1], _, _, _, _, _, comp_mot = self.memory_motion(motion_fea, keys[1], train)
                compactness_loss = (comp_rgb + comp_mot) / 2

            updated_fea = torch.cat([rgb_updated, mot_updated], dim=1)
            updated_fea = self.modality_fusion(updated_fea)
            fea = torch.cat([rgb_fea, motion_fea], dim=1)

            output = self.decoder(updated_fea, skip1, skip2, skip3)

            if train:
                if self.use_temporal:
                    return output, fea, updated_fea, keys, None, None, separateness_loss, compactness_loss, {}
                return output, fea, updated_fea, keys, None, None, separateness_loss, compactness_loss
            else:
                return output, fea, updated_fea, keys, None, None, None, None, None, compactness_loss

        if self.memory_mode == 'rgb_flow':
            flow_input = motion
            if flow_input is None:
                raise ValueError('flow input is required when memory_mode=rgb_flow')

            rgb_fea, skip1, skip2, skip3 = self.encoder(x)

            rgb_splits = torch.chunk(rgb_fea, self.num_memories, dim=1)
            rgb_outputs = []
            keys_rgb = keys[0]
            rgb_keys_out = []
            rgb_sep_losses = []
            rgb_comp_losses = []

            for i, split in enumerate(rgb_splits):
                if train:
                    updated_fea_i, k_i, _, _, sep_i, comp_i = self.rgb_memories[i](split, keys_rgb[i], train)
                    rgb_sep_losses.append(sep_i.unsqueeze(0))
                else:
                    updated_fea_i, k_i, _, _, _, _, _, comp_i = self.rgb_memories[i](split, keys_rgb[i], train)
                rgb_outputs.append(updated_fea_i)
                rgb_keys_out.append(k_i)
                rgb_comp_losses.append(comp_i.unsqueeze(0))

            rgb_updated = torch.cat(rgb_outputs, dim=1)
            compactness_loss_rgb = torch.cat(rgb_comp_losses).mean()
            if train:
                separateness_loss_rgb = torch.cat(rgb_sep_losses).mean()

            flow_fea = self.flow_encoder(flow_input)
            keys_flow = keys[1]

            if train:
                flow_updated, keys_flow_out, _, _, sep_flow, comp_flow = self.flow_memory(flow_fea, keys_flow, train)
                separateness_loss = (separateness_loss_rgb + sep_flow) / 2
                compactness_loss = (compactness_loss_rgb + comp_flow) / 2
            else:
                flow_updated, keys_flow_out, _, _, _, _, _, comp_flow = self.flow_memory(flow_fea, keys_flow, train)
                compactness_loss = (compactness_loss_rgb + comp_flow) / 2

            keys = [rgb_keys_out, keys_flow_out]

            updated_fea = torch.cat([rgb_updated, flow_updated], dim=1)
            updated_fea = self.flow_fusion(updated_fea)

            fea = torch.cat([rgb_fea, flow_fea], dim=1)

            output = self.decoder(updated_fea, skip1, skip2, skip3)

            if train:
                return output, fea, updated_fea, keys, None, None, separateness_loss, compactness_loss
            else:
                return output, fea, updated_fea, keys, None, None, None, None, None, compactness_loss

        fea, skip1, skip2, skip3 = self.encoder(x)
        if getattr(self, 'use_motion_branch', False):
            if motion is None:
                raise ValueError('motion input is required when use_motion_branch=True')
            motion_fea, _, _, _ = self.motion_encoder(motion)
            fea = self.bottleneck_fusion(torch.cat((fea, motion_fea), dim=1))

        aux = {}
        if self.use_temporal and train:
            temporal_feat = self.temporal_shared(fea)
            aux['order_logit'] = self.temporal_order_head(temporal_feat).squeeze(-1)
            aux['drop_logit'] = self.temporal_drop_head(temporal_feat)

        if train:
            updated_fea, keys, ss_q, ss_m, separateness_loss, compactness_loss = self._memory_forward(fea, keys, train)
            output = self.decoder(updated_fea, skip1, skip2, skip3)
            if self.use_temporal:
                return output, fea, updated_fea, keys, ss_q, ss_m, separateness_loss, compactness_loss, aux
            return output, fea, updated_fea, keys, ss_q, ss_m, separateness_loss, compactness_loss

        else:
            result = self._memory_forward(fea, keys, train)
            if self.memory_mode == 'multi':
                updated_fea, keys, ss_q, ss_m, _, _, _, compactness_loss = result
            else:
                updated_fea, keys, ss_q, ss_m, query_re, top1_keys, keys_ind, compactness_loss = result

            output = self.decoder(updated_fea, skip1, skip2, skip3)
            if self.memory_mode == 'multi':
                query_re, top1_keys, keys_ind = None, None, None
            return output, fea, updated_fea, keys, ss_q, ss_m, query_re, top1_keys, keys_ind, compactness_loss
        
                                          



    
    
