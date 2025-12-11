import os
import cv2
import numpy as np
import glob
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
import time

# ==================== HRNet IMPLEMENTATION CHÍNH XÁC ====================
# Copy từ các file gốc của project
class BatchNorm2d(nn.BatchNorm2d):
    def __init__(self, num_features, momentum=0.1, eps=1e-5):
        super(BatchNorm2d, self).__init__(num_features, momentum=momentum, eps=eps)
BN_MOMENTUM = 0.1
ALIGN_CORNERS = True
relu_inplace = True
def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=relu_inplace)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.downsample = downsample
        self.stride = stride
    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out = out + residual
        out = self.relu(out)
        return out
class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1,
                               bias=False)
        self.bn3 = BatchNorm2d(planes * self.expansion,
                               momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=relu_inplace)
        self.downsample = downsample
        self.stride = stride
    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out = out + residual
        out = self.relu(out)
        return out
class HighResolutionModule(nn.Module):
    def __init__(self, num_branches, blocks, num_blocks, num_inchannels,
                 num_channels, fuse_method, multi_scale_output=True):
        super(HighResolutionModule, self).__init__()
        self._check_branches(
            num_branches, blocks, num_blocks, num_inchannels, num_channels)
        self.num_inchannels = num_inchannels
        self.fuse_method = fuse_method
        self.num_branches = num_branches
        self.multi_scale_output = multi_scale_output
        self.branches = self._make_branches(
            num_branches, blocks, num_blocks, num_channels)
        self.fuse_layers = self._make_fuse_layers()
        self.relu = nn.ReLU(inplace=relu_inplace)
    def _check_branches(self, num_branches, blocks, num_blocks,
                        num_inchannels, num_channels):
        if num_branches != len(num_blocks):
            error_msg = 'NUM_BRANCHES({}) <> NUM_BLOCKS({})'.format(
                num_branches, len(num_blocks))
            raise ValueError(error_msg)
        if num_branches != len(num_channels):
            error_msg = 'NUM_BRANCHES({}) <> NUM_CHANNELS({})'.format(
                num_branches, len(num_channels))
            raise ValueError(error_msg)
        if num_branches != len(num_inchannels):
            error_msg = 'NUM_BRANCHES({}) <> NUM_INCHANNELS({})'.format(
                num_branches, len(num_inchannels))
            raise ValueError(error_msg)
    def _make_one_branch(self, branch_index, block, num_blocks, num_channels,
                         stride=1):
        downsample = None
        if stride != 1 or \
           self.num_inchannels[branch_index] != num_channels[branch_index] * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.num_inchannels[branch_index],
                          num_channels[branch_index] * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                BatchNorm2d(num_channels[branch_index] * block.expansion,
                            momentum=BN_MOMENTUM),
            )
        layers = []
        layers.append(block(self.num_inchannels[branch_index],
                            num_channels[branch_index], stride, downsample))
        self.num_inchannels[branch_index] = \
            num_channels[branch_index] * block.expansion
        for i in range(1, num_blocks[branch_index]):
            layers.append(block(self.num_inchannels[branch_index],
                                num_channels[branch_index]))
        return nn.Sequential(*layers)
    def _make_branches(self, num_branches, block, num_blocks, num_channels):
        branches = []
        for i in range(num_branches):
            branches.append(
                self._make_one_branch(i, block, num_blocks, num_channels))
        return nn.ModuleList(branches)
    def _make_fuse_layers(self):
        if self.num_branches == 1:
            return None
        num_branches = self.num_branches
        num_inchannels = self.num_inchannels
        fuse_layers = []
        for i in range(num_branches if self.multi_scale_output else 1):
            fuse_layer = []
            for j in range(num_branches):
                if j > i:
                    fuse_layer.append(nn.Sequential(
                        nn.Conv2d(num_inchannels[j],
                                  num_inchannels[i],
                                  1,
                                  1,
                                  0,
                                  bias=False),
                        BatchNorm2d(num_inchannels[i], momentum=BN_MOMENTUM)))
                elif j == i:
                    fuse_layer.append(None)
                else:
                    conv3x3s = []
                    for k in range(i-j):
                        if k == i - j - 1:
                            num_outchannels_conv3x3 = num_inchannels[i]
                            conv3x3s.append(nn.Sequential(
                                nn.Conv2d(num_inchannels[j],
                                          num_outchannels_conv3x3,
                                          3, 2, 1, bias=False),
                                BatchNorm2d(num_outchannels_conv3x3,
                                            momentum=BN_MOMENTUM)))
                        else:
                            num_outchannels_conv3x3 = num_inchannels[j]
                            conv3x3s.append(nn.Sequential(
                                nn.Conv2d(num_inchannels[j],
                                          num_outchannels_conv3x3,
                                          3, 2, 1, bias=False),
                                BatchNorm2d(num_outchannels_conv3x3,
                                            momentum=BN_MOMENTUM),
                                nn.ReLU(inplace=relu_inplace)))
                    fuse_layer.append(nn.Sequential(*conv3x3s))
            fuse_layers.append(nn.ModuleList(fuse_layer))
        return nn.ModuleList(fuse_layers)
    def get_num_inchannels(self):
        return self.num_inchannels
    def forward(self, x):
        if self.num_branches == 1:
            return [self.branches[0](x[0])]
        for i in range(self.num_branches):
            x[i] = self.branches[i](x[i])
        x_fuse = []
        for i in range(len(self.fuse_layers)):
            y = x[0] if i == 0 else self.fuse_layers[i][0](x[0])
            for j in range(1, self.num_branches):
                if i == j:
                    y = y + x[j]
                elif j > i:
                    width_output = x[i].shape[-1]
                    height_output = x[i].shape[-2]
                    y = y + F.interpolate(
                        self.fuse_layers[i][j](x[j]),
                        size=[height_output, width_output],
                        mode='bilinear', align_corners=ALIGN_CORNERS)
                else:
                    y = y + self.fuse_layers[i][j](x[j])
            x_fuse.append(self.relu(y))
        return x_fuse
class SpatialGather_Module(nn.Module):
    """
        Aggregate the context features according to the initial
        predicted probability distribution.
        Employ the soft-weighted method to aggregate the context.
    """
    def __init__(self, cls_num=0, scale=1):
        super(SpatialGather_Module, self).__init__()
        self.cls_num = cls_num
        self.scale = scale
    def forward(self, feats, probs):
        batch_size, c, h, w = probs.size(0), probs.size(1), probs.size(2), probs.size(3)
        probs = probs.view(batch_size, c, -1)
        feats = feats.view(batch_size, feats.size(1), -1)
        feats = feats.permute(0, 2, 1) # batch x hw x c
        probs = F.softmax(self.scale * probs, dim=2)# batch x k x hw
        ocr_context = torch.matmul(probs, feats)\
        .permute(0, 2, 1).unsqueeze(3)# batch x k x c
        return ocr_context
class _ObjectAttentionBlock(nn.Module):
    '''
    The basic implementation for object context block
    Input:
        N X C X H X W
    Parameters:
        in_channels : the dimension of the input feature map
        key_channels : the dimension after the key/query transform
        scale : choose the scale to downsample the input feature maps (save memory cost)
        bn_type : specify the bn type
    Return:
        N X C X H X W
    '''
    def __init__(self,
                 in_channels,
                 key_channels,
                 scale=1,
                 bn_type=None):
        super(_ObjectAttentionBlock, self).__init__()
        self.scale = scale
        self.in_channels = in_channels
        self.key_channels = key_channels
        self.pool = nn.MaxPool2d(kernel_size=(scale, scale))
        self.f_pixel = nn.Sequential(
            nn.Conv2d(in_channels=self.in_channels, out_channels=self.key_channels,
                kernel_size=1, stride=1, padding=0, bias=False),
            BatchNorm2d(self.key_channels),
            nn.ReLU(inplace=relu_inplace),
            nn.Conv2d(in_channels=self.key_channels, out_channels=self.key_channels,
                kernel_size=1, stride=1, padding=0, bias=False),
            BatchNorm2d(self.key_channels),
            nn.ReLU(inplace=relu_inplace),
        )
        self.f_object = nn.Sequential(
            nn.Conv2d(in_channels=self.in_channels, out_channels=self.key_channels,
                kernel_size=1, stride=1, padding=0, bias=False),
            BatchNorm2d(self.key_channels),
            nn.ReLU(inplace=relu_inplace),
            nn.Conv2d(in_channels=self.key_channels, out_channels=self.key_channels,
                kernel_size=1, stride=1, padding=0, bias=False),
            BatchNorm2d(self.key_channels),
            nn.ReLU(inplace=relu_inplace),
        )
        self.f_down = nn.Sequential(
            nn.Conv2d(in_channels=self.in_channels, out_channels=self.key_channels,
                kernel_size=1, stride=1, padding=0, bias=False),
            BatchNorm2d(self.key_channels),
            nn.ReLU(inplace=relu_inplace),
        )
        self.f_up = nn.Sequential(
            nn.Conv2d(in_channels=self.key_channels, out_channels=self.in_channels,
                kernel_size=1, stride=1, padding=0, bias=False),
            BatchNorm2d(self.in_channels),
            nn.ReLU(inplace=relu_inplace),
        )
    def forward(self, x, proxy):
        batch_size, h, w = x.size(0), x.size(2), x.size(3)
        if self.scale > 1:
            x = self.pool(x)
        query = self.f_pixel(x).view(batch_size, self.key_channels, -1)
        query = query.permute(0, 2, 1)
        key = self.f_object(proxy).view(batch_size, self.key_channels, -1)
        value = self.f_down(proxy).view(batch_size, self.key_channels, -1)
        value = value.permute(0, 2, 1)
        sim_map = torch.matmul(query, key)
        sim_map = (self.key_channels**-.5) * sim_map
        sim_map = F.softmax(sim_map, dim=-1)
        # add bg context ...
        context = torch.matmul(sim_map, value)
        context = context.permute(0, 2, 1).contiguous()
        context = context.view(batch_size, self.key_channels, *x.size()[2:])
        context = self.f_up(context)
        if self.scale > 1:
            context = F.interpolate(input=context, size=(h, w), mode='bilinear', align_corners=ALIGN_CORNERS)
        return context
class ObjectAttentionBlock2D(_ObjectAttentionBlock):
    def __init__(self,
                 in_channels,
                 key_channels,
                 scale=1,
                 bn_type=None):
        super(ObjectAttentionBlock2D, self).__init__(in_channels,
                                                     key_channels,
                                                     scale,
                                                     bn_type=bn_type)
class SpatialOCR_Module(nn.Module):
    """
    Implementation of the OCR module:
    We aggregate the global object representation to update the representation for each pixel.
    """
    def __init__(self,
                 in_channels,
                 key_channels,
                 out_channels,
                 scale=1,
                 dropout=0.1,
                 bn_type=None):
        super(SpatialOCR_Module, self).__init__()
        self.object_context_block = ObjectAttentionBlock2D(in_channels,
                                                           key_channels,
                                                           scale,
                                                           bn_type)
        _in_channels = 2 * in_channels
        self.conv_bn_dropout = nn.Sequential(
            nn.Conv2d(_in_channels, out_channels, kernel_size=1, padding=0, bias=False),
            BatchNorm2d(out_channels),
            nn.ReLU(inplace=relu_inplace),
            nn.Dropout2d(dropout)
        )
    def forward(self, feats, proxy_feats):
        context = self.object_context_block(feats, proxy_feats)
        output = self.conv_bn_dropout(torch.cat([context, feats], 1))
        return output
blocks_dict = {
    'BASIC': BasicBlock,
    'BOTTLENECK': Bottleneck
}
class HighResolutionNet(nn.Module):
    def __init__(self, config, **kwargs):
        global ALIGN_CORNERS
        extra = config['MODEL']['EXTRA']
        super(HighResolutionNet, self).__init__()
        ALIGN_CORNERS = config['MODEL']['ALIGN_CORNERS']
        # stem net
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = BatchNorm2d(64, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn2 = BatchNorm2d(64, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=relu_inplace)
        self.stage1_cfg = extra['STAGE1']
        num_channels = self.stage1_cfg['NUM_CHANNELS'][0]
        block = blocks_dict[self.stage1_cfg['BLOCK']]
        num_blocks = self.stage1_cfg['NUM_BLOCKS'][0]
        self.layer1 = self._make_layer(block, 64, num_channels, num_blocks)
        stage1_out_channel = block.expansion*num_channels
        self.stage2_cfg = extra['STAGE2']
        num_channels = self.stage2_cfg['NUM_CHANNELS']
        block = blocks_dict[self.stage2_cfg['BLOCK']]
        num_channels = [
            num_channels[i] * block.expansion for i in range(len(num_channels))]
        self.transition1 = self._make_transition_layer([stage1_out_channel], num_channels)
        self.stage2, pre_stage_channels = self._make_stage(self.stage2_cfg, num_channels)
        self.stage3_cfg = extra['STAGE3']
        num_channels = self.stage3_cfg['NUM_CHANNELS']
        block = blocks_dict[self.stage3_cfg['BLOCK']]
        num_channels = [
            num_channels[i] * block.expansion for i in range(len(num_channels))]
        self.transition2 = self._make_transition_layer(pre_stage_channels, num_channels)
        self.stage3, pre_stage_channels = self._make_stage(self.stage3_cfg, num_channels)
        self.stage4_cfg = extra['STAGE4']
        num_channels = self.stage4_cfg['NUM_CHANNELS']
        block = blocks_dict[self.stage4_cfg['BLOCK']]
        num_channels = [
            num_channels[i] * block.expansion for i in range(len(num_channels))]
        self.transition3 = self._make_transition_layer(pre_stage_channels, num_channels)
        self.stage4, pre_stage_channels = self._make_stage(self.stage4_cfg, num_channels, multi_scale_output=True)
        last_inp_channels = int(np.sum(pre_stage_channels))
        ocr_mid_channels = config['MODEL']['OCR']['MID_CHANNELS']
        ocr_key_channels = config['MODEL']['OCR']['KEY_CHANNELS']
        self.conv3x3_ocr = nn.Sequential(
            nn.Conv2d(last_inp_channels, ocr_mid_channels, kernel_size=3, stride=1, padding=1),
            BatchNorm2d(ocr_mid_channels),
            nn.ReLU(inplace=relu_inplace),
        )
        self.ocr_gather_head = SpatialGather_Module(config['DATASET']['NUM_CLASSES'])
        self.ocr_distri_head = SpatialOCR_Module(in_channels=ocr_mid_channels,
                                                 key_channels=ocr_key_channels,
                                                 out_channels=ocr_mid_channels,
                                                 scale=1,
                                                 dropout=0.05,
                                                 )
        self.cls_head = nn.Conv2d(
            ocr_mid_channels, config['DATASET']['NUM_CLASSES'], kernel_size=1, stride=1, padding=0, bias=True)
        self.aux_head = nn.Sequential(
            nn.Conv2d(last_inp_channels, last_inp_channels, kernel_size=1, stride=1, padding=0),
            BatchNorm2d(last_inp_channels),
            nn.ReLU(inplace=relu_inplace),
            nn.Conv2d(last_inp_channels, config['DATASET']['NUM_CLASSES'], kernel_size=1, stride=1, padding=0, bias=True)
        )
      
    def _make_transition_layer(self, num_channels_pre_layer, num_channels_cur_layer):
        num_branches_cur = len(num_channels_cur_layer)
        num_branches_pre = len(num_channels_pre_layer)
        transition_layers = []
        for i in range(num_branches_cur):
            if i < num_branches_pre:
                if num_channels_cur_layer[i] != num_channels_pre_layer[i]:
                    transition_layers.append(nn.Sequential(
                        nn.Conv2d(num_channels_pre_layer[i], num_channels_cur_layer[i], 3, 1, 1, bias=False),
                        BatchNorm2d(num_channels_cur_layer[i], momentum=BN_MOMENTUM),
                        nn.ReLU(inplace=relu_inplace)))
                else:
                    transition_layers.append(None)
            else:
                conv3x3s = []
                for j in range(i+1-num_branches_pre):
                    inchannels = num_channels_pre_layer[-1]
                    outchannels = num_channels_cur_layer[i] if j == i-num_branches_pre else inchannels
                    conv3x3s.append(nn.Sequential(
                        nn.Conv2d(inchannels, outchannels, 3, 2, 1, bias=False),
                        BatchNorm2d(outchannels, momentum=BN_MOMENTUM),
                        nn.ReLU(inplace=relu_inplace)))
                transition_layers.append(nn.Sequential(*conv3x3s))
        return nn.ModuleList(transition_layers)
    def _make_layer(self, block, inplanes, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                BatchNorm2d(planes * block.expansion, momentum=BN_MOMENTUM),
            )
        layers = []
        layers.append(block(inplanes, planes, stride, downsample))
        inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(inplanes, planes))
        return nn.Sequential(*layers)
    def _make_stage(self, layer_config, num_inchannels, multi_scale_output=True):
        num_modules = layer_config['NUM_MODULES']
        num_branches = layer_config['NUM_BRANCHES']
        num_blocks = layer_config['NUM_BLOCKS']
        num_channels = layer_config['NUM_CHANNELS']
        block = blocks_dict[layer_config['BLOCK']]
        fuse_method = layer_config['FUSE_METHOD']
        modules = []
        for i in range(num_modules):
            if not multi_scale_output and i == num_modules - 1:
                reset_multi_scale_output = False
            else:
                reset_multi_scale_output = True
            modules.append(
                HighResolutionModule(num_branches, block, num_blocks, num_inchannels,
                                     num_channels, fuse_method, reset_multi_scale_output)
            )
            num_inchannels = modules[-1].get_num_inchannels()
        return nn.Sequential(*modules), num_inchannels
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.layer1(x)
        x_list = []
        for i in range(self.stage2_cfg['NUM_BRANCHES']):
            if self.transition1[i] is not None:
                x_list.append(self.transition1[i](x))
            else:
                x_list.append(x)
        y_list = self.stage2(x_list)
        x_list = []
        for i in range(self.stage3_cfg['NUM_BRANCHES']):
            if self.transition2[i] is not None:
                if i < self.stage2_cfg['NUM_BRANCHES']:
                    x_list.append(self.transition2[i](y_list[i]))
                else:
                    x_list.append(self.transition2[i](y_list[-1]))
            else:
                x_list.append(y_list[i])
        y_list = self.stage3(x_list)
        x_list = []
        for i in range(self.stage4_cfg['NUM_BRANCHES']):
            if self.transition3[i] is not None:
                if i < self.stage3_cfg['NUM_BRANCHES']:
                    x_list.append(self.transition3[i](y_list[i]))
                else:
                    x_list.append(self.transition3[i](y_list[-1]))
            else:
                x_list.append(y_list[i])
        x = self.stage4(x_list)
        # Upsampling
        x0_h, x0_w = x[0].size(2), x[0].size(3)
        x1 = F.interpolate(x[1], size=(x0_h, x0_w), mode='bilinear', align_corners=ALIGN_CORNERS)
        x2 = F.interpolate(x[2], size=(x0_h, x0_w), mode='bilinear', align_corners=ALIGN_CORNERS)
        x3 = F.interpolate(x[3], size=(x0_h, x0_w), mode='bilinear', align_corners=ALIGN_CORNERS)
        feats = torch.cat([x[0], x1, x2, x3], 1)
        out_aux_seg = []
        # ocr
        out_aux = self.aux_head(feats)
        # compute contrast feature
        feats = self.conv3x3_ocr(feats)
        context = self.ocr_gather_head(feats, out_aux)
        feats = self.ocr_distri_head(feats, context)
        out = self.cls_head(feats)
        out_aux_seg.append(out_aux)
        out_aux_seg.append(out)
        return out_aux_seg
def get_seg_model(cfg, **kwargs):
    model = HighResolutionNet(cfg, **kwargs)
    return model
# ==================== CÁC HÀM TIỆN ÍCH ====================
def load_config_from_yaml(yaml_path):
    """Load config từ file YAML"""
    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    return config
def create_model_from_config(config):
    """Tạo model từ config"""
    return get_seg_model(config)
# ==================== Preprocessing Functions ====================
def pad_to_multiple(img, multiple=32, pad_value=0):
    h, w = img.shape[:2]
    nh = int(math.ceil(h / multiple) * multiple)
    nw = int(math.ceil(w / multiple) * multiple)
    pad_h = nh - h
    pad_w = nw - w
    if pad_h == 0 and pad_w == 0:
        return img
    return cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, borderType=cv2.BORDER_CONSTANT, value=pad_value)
def resize_if_needed(img, target_min=None, target_max=None):
    if target_min is None and target_max is None:
        return img
    h, w = img.shape[:2]
    short, long = min(h, w), max(h, w)
    scale = 1.0
    if target_min is not None and short != target_min:
        scale = max(scale, target_min / float(short))
    if target_max is not None and long != target_max:
        scale = min(scale, target_max / float(long)) if long * scale > target_max else scale
    if abs(scale - 1.0) < 1e-6:
        return img
    nh, nw = int(round(h * scale)), int(round(w * scale))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
def apply_clahe_gray(gray, clip_limit=2.0, tile_grid_size=(8,8)):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)
def preprocess_image_autokary(img_bgr, to_rgb=True, do_clahe=True, clahe_limit=2.0, \
                             clahe_tiles=8, do_denoise=True, denoise_h=5,
                             resize_short=512, resize_long=512, pad_mult=32):
    """Preprocess ảnh giống pipeline training"""
    # 1) Resize giữ tỉ lệ
    img = resize_if_needed(img_bgr, target_min=resize_short, target_max=resize_long)
    # 2) Pad tới bội số
    img = pad_to_multiple(img, multiple=pad_mult, pad_value=0)
    # 3) -> Gray
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 4) CLAHE
    if do_clahe:
        gray = apply_clahe_gray(gray, clip_limit=clahe_limit, tile_grid_size=(clahe_tiles, clahe_tiles))
    # 5) Denoise
    if do_denoise:
        gray = cv2.fastNlMeansDenoising(gray, h=denoise_h)
    # 6) Lên 3 kênh
    if to_rgb:
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        out = rgb
    else:
        out = gray
    return out
# ==================== Background Removal Class ====================
class HRNetBackgroundRemoval:
    def __init__(self, model_path, config_path=None, device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
      
        # Load config từ YAML
        if config_path and os.path.exists(config_path):
            self.config = load_config_from_yaml(config_path)
            print(f"Loaded config from: {config_path}")
        else:
            # Config mặc định nếu không có YAML
            self.config = {
                'MODEL': {
                    'EXTRA': {
                        'STAGE1': {'NUM_MODULES': 1, 'NUM_BRANCHES': 1, 'BLOCK': 'BOTTLENECK', 'NUM_BLOCKS': [2], 'NUM_CHANNELS': [64], 'FUSE_METHOD': 'SUM'},
                        'STAGE2': {'NUM_MODULES': 1, 'NUM_BRANCHES': 2, 'BLOCK': 'BASIC', 'NUM_BLOCKS': [2,2], 'NUM_CHANNELS': [18, 36], 'FUSE_METHOD': 'SUM'},
                        'STAGE3': {'NUM_MODULES': 2, 'NUM_BRANCHES': 3, 'BLOCK': 'BASIC', 'NUM_BLOCKS': [2,2,2], 'NUM_CHANNELS': [18, 36, 72], 'FUSE_METHOD': 'SUM'},
                        'STAGE4': {'NUM_MODULES': 2, 'NUM_BRANCHES': 4, 'BLOCK': 'BASIC', 'NUM_BLOCKS': [2,2,2,2], 'NUM_CHANNELS': [18, 36, 72, 144], 'FUSE_METHOD': 'SUM'},
                    },
                    'OCR': {
                        'MID_CHANNELS': 128,
                        'KEY_CHANNELS': 64,
                        'DROPOUT': 0.05,
                        'SCALE': 1
                    }
                },
                'DATASET': {
                    'NUM_CLASSES': 2
                }
            }
            print("Using default config")
      
        # Tạo model từ config
        self.model = create_model_from_config(self.config)
        self.load_model(model_path) # Gọi hàm load_model
        self.model.to(self.device)
        self.model.eval()
        print("HRNet+OCR model initialized successfully!")
      
        # Mean/std theo stats.json thực tế
        self.mean = np.array([0.8186647295951843, 0.8186647295951843, 0.8186647295951843])
        self.std = np.array([0.12916040420532227, 0.12916040420532227, 0.12916040420532227])
  
    def load_model(self, model_path):
        """Load model từ checkpoint"""
        try:
            print(f"Loading model from: {model_path}")
            checkpoint = torch.load(model_path, map_location=self.device)
            print("Checkpoint loaded successfully!")
          
            # DEBUG: Kiểm tra nội dung checkpoint
            print(f"Checkpoint keys: {list(checkpoint.keys())}")
          
            # Lấy state_dict từ checkpoint
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
                print(" Using 'state_dict' from checkpoint")
            elif 'model_state' in checkpoint:
                state_dict = checkpoint['model_state']
                print("Using 'model_state' from checkpoint")
            elif 'model' in checkpoint:
                state_dict = checkpoint['model']
                print("Using 'model' from checkpoint")
            else:
                state_dict = checkpoint
                print("Using direct checkpoint as state_dict")
          
            print(f"Loaded state_dict with {len(state_dict)} parameters")
          
            # DEBUG: Kiểm tra keys của state_dict
            print(f"First 10 keys in state_dict:")
            for i, key in enumerate(list(state_dict.keys())[:10]):
                shape = state_dict[key].shape if hasattr(state_dict[key], 'shape') else 'scalar'
                print(f" {i}: {key} - shape: {shape}")
          
            # DEBUG: Kiểm tra model parameters trước khi load
            print(f"Model parameters before loading:")
            model_params = list(self.model.named_parameters())
            print(f" Total model parameters: {len(model_params)}")
            for i, (name, param) in enumerate(model_params[:3]):
                print(f" {i}: {name} - shape: {param.shape}")
          
            # Load weights với strict=False
            print("Loading state_dict to model...")
            missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
          
            print(f"Missing keys: {len(missing_keys)}")
            if missing_keys:
                print(" First 10 missing keys:")
                for key in missing_keys[:10]:
                    print(f" - {key}")
          
            print(f"Unexpected keys: {len(unexpected_keys)}")
            if unexpected_keys:
                print(" First 10 unexpected keys:")
                for key in unexpected_keys[:10]:
                    print(f" - {key}")
          
            print("Model weights loaded successfully!")
          
        except Exception as e:
            print(f"Error loading model: {e}")
            print(f"Error type: {type(e).__name__}")
            import traceback
            traceback.print_exc()
            raise
  
    def preprocess_image(self, image):
        """Preprocess ảnh đầu vào"""
        image_preprocessed = preprocess_image_autokary(
            image,
            to_rgb=True,
            do_clahe=True,
            clahe_limit=2.0,
            clahe_tiles=8,
            do_denoise=True,
            denoise_h=5,
            resize_short=512,
            resize_long=512,
            pad_mult=32
        )
      
        original_size = image.shape[:2]
        processed_size = image_preprocessed.shape[:2]
      
        print(f"Original: {original_size} -> Preprocessed: {processed_size}")
      
        # Normalize
        image_normalized = image_preprocessed.astype(np.float32) / 255.0
        image_normalized = (image_normalized - self.mean) / self.std
      
        # Chuyển HWC -> CHW
        image_tensor = torch.from_numpy(image_normalized).permute(2, 0, 1).unsqueeze(0)
      
        print(f"Tensor range: [{image_tensor.min():.3f}, {image_tensor.max():.3f}]")
      
        return image_tensor.float(), original_size
    def predict_mask(self, image_tensor):
        """Dự đoán mask"""
        with torch.no_grad():
            image_tensor = image_tensor.to(self.device)
            print(f"Input tensor stats - min: {image_tensor.min():.3f}, max: {image_tensor.max():.3f}, mean: {image_tensor.mean():.3f}")
          
            # DEBUG: Kiểm tra model output chi tiết
            print(f"Model training mode: {self.model.training}")
          
            output = self.model(image_tensor)
          
            # Debug output
            if isinstance(output, (list, tuple)):
                print(f"Output is tuple/list with {len(output)} elements")
                for i, out in enumerate(output):
                    print(f"Output[{i}] shape: {out.shape}, range: [{out.min():.3f}, {out.max():.3f}]")
                    print(f"Output[{i}] mean: {out.mean():.3f}, std: {out.std():.3f}")
                logits = output[1] # Lấy main output
            else:
                print(f"Output shape: {output.shape}, range: [{output.min():.3f}, {out.max():.3f}]")
                print(f"Output mean: {output.mean():.3f}, std: {output.std():.3f}")
                logits = output
          
            print(f"Final logits range: [{logits.min():.3f}, {logits.max():.3f}]")
            print(f"Logits mean: {logits.mean():.3f}, std: {logits.std():.3f}")
          
            return logits
    def postprocess_mask(self, logits, original_size):
        """Postprocess mask"""
        print(f"Before softmax - logits range: [{logits.min():.3f}, {logits.max():.3f}]")
      
        # Softmax để lấy probability
        probs = F.softmax(logits, dim=1)
      
        print(f"After softmax - probs range: [{probs.min():.3f}, {probs.max():.3f}]")
        print(f"Class 0 (background) mean: {probs[0, 0].mean():.3f}")
        print(f"Class 1 (foreground) mean: {probs[0, 1].mean():.3f}")
      
        # FIX: Đảo ngược classes - có thể model được train với label ngược
        # Thử cả class 0 và class 1 để xem cái nào đúng
        foreground_prob_class0 = probs[0, 0].cpu().numpy() # Class 0 có thể là foreground
        foreground_prob_class1 = probs[0, 1].cpu().numpy() # Class 1 có thể là foreground
      
        print(f"Testing both classes:")
        print(f"Class 0 range: [{foreground_prob_class0.min():.3f}, {foreground_prob_class0.max():.3f}]")
        print(f"Class 1 range: [{foreground_prob_class1.min():.3f}, {foreground_prob_class1.max():.3f}]")
      
        # Chọn class có probability cao hơn làm foreground
        if foreground_prob_class0.mean() > foreground_prob_class1.mean():
            print("Using Class 0 as foreground (model might have reversed labels)")
            foreground_prob = foreground_prob_class0
        else:
            print("Using Class 1 as foreground")
            foreground_prob = foreground_prob_class1
      
        # Resize về kích thước gốc
        if foreground_prob.shape != original_size:
            foreground_prob = cv2.resize(foreground_prob,
                                       (original_size[1], original_size[0]),
                                       interpolation=cv2.INTER_LINEAR)
      
        # Áp dụng threshold
        binary_mask = (foreground_prob > 0.5).astype(np.uint8)
      
        # Thống kê
        foreground_pixels = np.sum(binary_mask)
        total_pixels = binary_mask.size
        foreground_ratio = foreground_pixels / total_pixels
      
        print(f"Foreground pixels: {foreground_pixels}/{total_pixels} ({foreground_ratio*100:.1f}%)")
      
        # Điều chỉnh threshold nếu cần
        if foreground_ratio < 0.01 or foreground_ratio > 0.99:
            print("Suspicious foreground ratio, trying threshold adjustment...")
            best_threshold = 0.5
            best_ratio = foreground_ratio
          
            # Tìm threshold tốt nhất
            for threshold in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
                test_mask = (foreground_prob > threshold).astype(np.uint8)
                test_ratio = np.sum(test_mask) / total_pixels
                print(f"Threshold {threshold}: {np.sum(test_mask)}/{total_pixels} ({test_ratio*100:.1f}%)")
              
                # Chọn threshold cho ratio hợp lý (10-90%)
                if 0.1 <= test_ratio <= 0.9:
                    best_threshold = threshold
                    best_ratio = test_ratio
                    break
          
            binary_mask = (foreground_prob > best_threshold).astype(np.uint8)
            print(f"Selected threshold: {best_threshold} (ratio: {best_ratio*100:.1f}%)")
      
        return binary_mask
# ==================== Main Processing Functions ====================
class BackgroundSeparator:
    def __init__(self, model_path, config_path=None):
        print("Initializing HRNet Background Separator...")
        self.model = HRNetBackgroundRemoval(model_path, config_path)
        print("HRNet+OCR model ready for inference!")
  
    def remove_background(self, image_path):
        """Tách nền từ ảnh và trả về mask"""
        # Đọc ảnh
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"❌ Cannot read image: {image_path}")
      
        print(f"Processing image: {os.path.basename(image_path)}")
        print(f"Original size: {image.shape[1]}x{image.shape[0]}, channels: {image.shape[2]}")
      
        # Preprocess
        input_tensor, original_size = self.model.preprocess_image(image)
        print(f"Input tensor shape: {input_tensor.shape}")
      
        # Predict
        logits = self.model.predict_mask(input_tensor)
        print(f"Logits shape: {logits.shape}")
      
        # Postprocess
        binary_mask = self.model.postprocess_mask(logits, original_size)
        print(f"Mask generated: {binary_mask.shape}")
        return binary_mask, image

# Wrapper class cho tích hợp
# ==================== WRAPPER CHO GUI (THAY ĐOẠN CUỐI FILE) ====================
class HRNetSeparator:
    def __init__(self):
        model_path = "hrnet_ocr_autokary2022.pth"
        config_path = "chromosome_seg_hrnet_ocr_w18_512x512.yaml"
        self.separator = BackgroundSeparator(model_path, config_path)

    def separate(self, image_path):
        import time
        start_time = time.time()
        mask, original_image = self.separator.remove_background(image_path)
        red_background_layer = np.full_like(original_image, (0, 0, 255), dtype=np.uint8) 
        translucent_red_background = cv2.addWeighted(
            original_image, 
            0.5,              
            red_background_layer,
            0.5,               
            0
        )

        gray_chromosomes = np.full_like(original_image, (200, 200, 200), dtype=np.uint8)

        translucent_red_background[mask > 0] = gray_chromosomes[mask > 0]

        overlay = translucent_red_background
        # ==========================================================
        
        end_time = time.time()
        return mask * 255, overlay, end_time - start_time