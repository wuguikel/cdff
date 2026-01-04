import torch
import torch.nn as nn
import torch.nn.functional as F
from .conv import Conv
from typing import Tuple, Union

def ConvModule(in_channels: int,
            out_channels: int,
            kernel_size: int,
            stride: int = 1,
            padding: int = 0,
            dilation: int = 1,
            groups: int = 1,
            act_cfg = True):
    return Conv(in_channels, out_channels, kernel_size, stride, padding, groups, dilation, act_cfg)

class SpatialAggregation(nn.Module):
    def __init__(self, 
                 in_channels,
                 out_channels,
                 require_offset,
                 groups):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.groups = groups
        self.require_offset = require_offset
        if self.require_offset:
            self.conv_attn = nn.Conv2d(
                                    in_channels[0],
                                    4 * 2 * groups,
                                    kernel_size=1,
                                    stride=1,
                                    padding=0,
                                    dilation=1,
                                    bias=True)
        self.init_weights()

    def init_weights(self):
        if hasattr(self, 'conv_attn'):
            self.conv_attn.weight.data.zero_()
            self.conv_attn.bias.data.zero_()
    
    def coords_grid(self, offsets, H, W):
        xx = torch.arange(0, W, device=offsets.device, requires_grad=False, dtype=offsets.dtype)
        yy = torch.arange(0, H, device=offsets.device, requires_grad=False, dtype=offsets.dtype)
        yy, xx = torch.meshgrid(yy, xx)
        offsets = offsets.view(-1,2,H,W)
        xx = xx + offsets[:,0]
        yy = yy + offsets[:,1]
        xx *= (2/max(W - 1, 1))
        yy *= (2/max(H - 1, 1))
        grid = torch.stack((xx,yy), -1)
        grid -= 1
        return grid
        
    def forward(self, x):
        if not self.require_offset:
            return [x[0],]
            
        if isinstance(x, tuple):
            x, k = x
        if not x.is_contiguous():
            x = x.contiguous()
        if k is None:
            k = x
        B, _, H, W = k.shape
        offsets = self.conv_attn(k)
        offsets = self.coords_grid(offsets, H, W)
        x = x.view(offsets.shape[0], -1, H, W)
        out = F.grid_sample(
                    x,
                    offsets,
                    mode='bilinear',
                    padding_mode='zeros',
                    align_corners=False)
        return [out.view(B,-1,H,W)]
        
class CDFFHead(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 num_stages):
        super(CDFFHead, self).__init__()
        assert isinstance(in_channels, (tuple,list)) and isinstance(out_channels, (tuple,list)) and len(out_channels)==2
        self.out_channels = out_channels

        self.num_stages=num_stages

        self.task_transform_convs=nn.ModuleList()
        self.scale_transform_convs=nn.ModuleList()
        self.fusion_convs=nn.ModuleList()
        self.main_convs=nn.ModuleList()
        num_scales = len(in_channels)
        for i_scale in range(num_scales):
            self.task_transform_convs.append(nn.ModuleList())
            self.scale_transform_convs.append(nn.ModuleList())
            self.fusion_convs.append(nn.ModuleList())
            self.main_convs.append(nn.ModuleList())
            for i_task in range(2):
                self.task_transform_convs[i_scale].append(nn.ModuleList())
                self.fusion_convs[i_scale].append(nn.ModuleList())
                self.scale_transform_convs[i_scale].append(nn.ModuleList())
                self.main_convs[i_scale].append(nn.ModuleList())
                for i_stage in range(self.num_stages):
                    tmp_convs = nn.Identity() if (i_stage,i_scale,i_task) in ((0,num_scales-1,0),(0,1,0),(0,0,0)) \
                                                else self.build_trans(i_scale, i_stage, i_task, out_channels[1-i_task], in_channels, out_channels)
                    self.task_transform_convs[i_scale][i_task].append(tmp_convs)

                    tmp_convs = nn.Identity() if (i_stage,i_scale,i_task) in ((0,num_scales-1,0),(0,num_scales-1,1),(1,0,0),(1,0,1)) \
                                    else self.build_trans(i_scale, i_stage, i_task, out_channels[i_task], in_channels, out_channels)
                    self.scale_transform_convs[i_scale][i_task].append(tmp_convs)

                    if (i_stage,i_scale,i_task) in ((0,num_scales-1,0),):
                        tmp_convs=nn.Identity()
                    else:
                        tmp_convs=nn.ModuleList()
                        tmp_out_channels = out_channels[i_task] if i_stage>0 else in_channels[i_scale]
                        if not isinstance(self.task_transform_convs[i_scale][i_task][i_stage],nn.Identity):
                            tmp_out_channels = tmp_out_channels+self.task_transform_convs[i_scale][i_task][i_stage][-1].out_channels
                        if not isinstance(self.scale_transform_convs[i_scale][i_task][i_stage],nn.Identity):
                            tmp_out_channels = tmp_out_channels+self.scale_transform_convs[i_scale][i_task][i_stage][-1].out_channels
                        tmp_convs.append(
                                ConvModule(
                                    tmp_out_channels,
                                    out_channels[i_task] if i_stage>0 else in_channels[i_scale],
                                    1,
                                    padding=0,
                                    act_cfg=False,
                                    groups=1))
                    self.fusion_convs[i_scale][i_task].append(tmp_convs)

                    tmp_convs=nn.ModuleList()
                    is_dw = not isinstance(self.fusion_convs[i_scale][i_task][i_stage], nn.Identity)
                    tmp_in_channels = out_channels[i_task] if i_stage>0 else in_channels[i_scale]
                    if is_dw:
                        tmp_convs.append(nn.Sequential(
                            ConvModule(
                                tmp_in_channels,
                                tmp_in_channels,
                                3,
                                padding=1,
                                groups=tmp_in_channels),
                            ConvModule(
                                tmp_in_channels,
                                out_channels[i_task],
                                1,
                                padding=0,
                                groups=1)))
                    else:
                        tmp_convs.append(
                            ConvModule(
                                tmp_in_channels,
                                out_channels[i_task],
                                3,
                                padding=1,
                                groups=1))
                    self.main_convs[i_scale][i_task].append(tmp_convs)

    def build_trans(self, i_scale, i_stage, i_task, feat_channels, in_channels, out_channels):
        tmp_convs=nn.ModuleList()
        require_offset = max(out_channels)==feat_channels
        fuse_channels = feat_channels if require_offset else feat_channels//2
        tmp_convs.append(
                ConvModule(
                    feat_channels,
                    fuse_channels,
                    1,
                    padding=0,
                    groups=1,
                    act_cfg=nn.ReLU()))
        tmp_convs.append(
                SpatialAggregation(
                    (out_channels[i_task] if i_stage>0 else in_channels[i_scale], fuse_channels),
                    fuse_channels,
                    require_offset,
                    4))
        return tmp_convs

    def resize(self, x_in, x_like):
        if x_in.shape[-1]>x_like.shape[-1]:
            return F.avg_pool2d(x_in,2,2)
        else:
            return F.interpolate(x_in, size=(x_like.shape[-2:]), mode='bilinear')
            
    def forward(self, x_pyd):
        num_scales = len(x_pyd)
        x_mat = []
        for i_stage in range(self.num_stages):
            x_mat.append([])
            for i_scale in range(num_scales):
                x_mat[i_stage].append([])
                for i_task in range(2):
                    x_mat[i_stage][i_scale].append(None)

        for i_stage in range(self.num_stages):
            step_scale = 1 if i_stage%2 == 0 else -1
            scans_scale = range(num_scales-1,-1,-1) if i_stage%2 == 0 else range(num_scales)
            for i_scale in scans_scale:
                for i_task in range(2):
                    if i_stage==0:
                        x_main = x_pyd[i_scale]
                    else:
                        x_main = x_mat[i_stage-1][i_scale][i_task]
                        
                    x_sub = []
                    idx_sub = i_stage -1 + i_task
                    if idx_sub>=0:
                        x_from_task = x_mat[idx_sub][i_scale][1-i_task]
                        for conv in self.task_transform_convs[i_scale][i_task][i_stage]:
                            if isinstance(conv, SpatialAggregation):
                                x_from_task = conv((x_from_task, x_main))
                            else:
                                x_from_task = conv(x_from_task)
                        x_sub.append(x_from_task)

                    idx_sub = i_scale + step_scale
                    if idx_sub>=0 and idx_sub<num_scales:
                        x_from_scale = x_mat[i_stage][idx_sub][i_task]
                        if step_scale > 0:
                            is_resized = False
                            for conv in self.scale_transform_convs[i_scale][i_task][i_stage]:
                                if isinstance(conv, SpatialAggregation):
                                    is_resized = True
                                    x_from_scale = self.resize(x_from_scale, x_pyd[i_scale])
                                    x_from_scale = conv((x_from_scale, x_main))
                                else:
                                    x_from_scale = conv(x_from_scale)
                            if not is_resized:
                                x_from_scale = self.resize(x_from_scale, x_pyd[i_scale])
                        else:
                            x_from_scale = self.resize(x_from_scale, x_pyd[i_scale])
                            for conv in self.scale_transform_convs[i_scale][i_task][i_stage]:
                                if isinstance(conv, SpatialAggregation):
                                    x_from_scale = conv((x_from_scale, x_main))
                                else:
                                    x_from_scale = conv(x_from_scale)
                        x_sub.append(x_from_scale)
                    
                    if len(x_sub) > 0:
                        x_main = [x_main]
                        for x in x_sub:
                            x_main.extend(x)
                        x_main = torch.cat(x_main, dim=1)
                        for conv in self.fusion_convs[i_scale][i_task][i_stage]:
                            x_main = conv(x_main)
   
                    for conv in self.main_convs[i_scale][i_task][i_stage]:
                        x_main = conv(x_main)
                    x_mat[i_stage][i_scale][i_task] = x_main

        outs = []
        for i_scale in range(num_scales):
            outs.append(tuple(x_mat[-1][i_scale][-1::-1]))
        return tuple(outs)