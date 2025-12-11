import os
import cv2
import numpy as np
import torch
import time
from mmengine.config import Config
from mmseg.apis import init_model, inference_model
import torch
original_load = torch.load
torch.load = lambda *args, **kwargs: original_load(*args, **{**kwargs, 'weights_only': False})
# Nội dung từ custom_config.py (chuyển thành dict cho Config)
config_dict = {
    'backbone_norm_cfg': dict(requires_grad=True, type='LN'),
    'classes': (
        'background',
        'chromosome',
    ),
    'crop_size': (
        512,
        512,
    ),
    'data_preprocessor': dict(
        bgr_to_rgb=True,
        mean=[
            123.675,
            116.28,
            103.53,
        ],
        pad_val=0,
        seg_pad_val=255,
        std=[
            58.395,
            57.12,
            57.375,
        ],
        type='SegDataPreProcessor'),
    'data_root': 'my_dataset/',
    'dataset_type': 'ChromosomeDataset',
    'default_hooks': dict(
        checkpoint=dict(interval=4000, type='CheckpointHook'),
        logger=dict(interval=100, type='LoggerHook'),
        sampler_seed=dict(type='DistSamplerSeedHook')),
    'default_scope': 'mmseg',
    'env_cfg': dict(
        cudnn_benchmark=True,
        device='cuda',
        dist_cfg=dict(backend='nccl'),
        mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0)),
    'launcher': 'none',
    'load_from': 'work_dirs/custom_config/epoch_1.pth',
    'log_level': 'INFO',
    'log_processor': dict(by_epoch=False),
    'model': dict(
        auxiliary_head=dict(
            align_corners=False,
            channels=256,
            concat_input=False,
            dropout_ratio=0.1,
            in_channels=384,
            in_index=2,
            loss_decode=dict(
                loss_weight=0.4, type='CrossEntropyLoss', use_sigmoid=False),
            norm_cfg=dict(requires_grad=True, type='BN'),
            num_classes=2,
            num_convs=1,
            type='FCNHead'),
        backbone=dict(
            act_cfg=dict(type='GELU'),
            attn_drop_rate=0.0,
            depths=[
                2,
                2,
                6,
                2,
            ],
            drop_path_rate=0.3,
            drop_rate=0.0,
            embed_dims=96,
            init_cfg=None,
            mlp_ratio=4,
            norm_cfg=dict(requires_grad=True, type='LN'),
            num_heads=[
                3,
                6,
                12,
                24,
            ],
            out_indices=(
                0,
                1,
                2,
                3,
            ),
            patch_norm=True,
            patch_size=4,
            pretrain_img_size=224,
            qk_scale=None,
            qkv_bias=True,
            strides=(
                4,
                2,
                2,
                2,
            ),
            type='SwinTransformer',
            use_abs_pos_embed=False,
            window_size=7,
            with_cp=False),
        data_preprocessor=dict(
            bgr_to_rgb=True,
            mean=[
                123.675,
                116.28,
                103.53,
            ],
            pad_val=0,
            seg_pad_val=255,
            size=(
                512,
                512,
            ),
            std=[
                58.395,
                57.12,
                57.375,
            ],
            type='SegDataPreProcessor'),
        decode_head=dict(
            align_corners=False,
            channels=512,
            dropout_ratio=0.1,
            in_channels=[
                96,
                192,
                384,
                768,
            ],
            in_index=[
                0,
                1,
                2,
                3,
            ],
            loss_decode=dict(
                loss_weight=1.0, type='CrossEntropyLoss', use_sigmoid=False),
            norm_cfg=dict(requires_grad=True, type='BN'),
            num_classes=2,
            pool_scales=(
                1,
                2,
                3,
                6,
            ),
            type='UPerHead'),
        pretrained=None,
        test_cfg=dict(mode='whole'),
        train_cfg=dict(),
        type='EncoderDecoder'),
    'norm_cfg': dict(requires_grad=True, type='SyncBN'),
    'optim_wrapper': dict(
        optimizer=dict(lr=0.0001, type='AdamW', weight_decay=0.05),
        paramwise_cfg=dict(
            custom_keys=dict(
                absolute_pos_embed=dict(decay_mult=0.0),
                norm=dict(decay_mult=0.0),
                relative_position_bias_table=dict(decay_mult=0.0))),
        type='OptimWrapper'),
    'palette': [
        [
            0,
            0,
            0,
        ],
        [
            255,
            255,
            255,
        ],
    ],
    'param_scheduler': [
        dict(
            begin=0, by_epoch=False, end=4000, start_factor=1e-06,
            type='LinearLR'),
        dict(
            begin=4000,
            by_epoch=False,
            end=40000,
            eta_min=0.0,
            power=1.0,
            type='PolyLR'),
    ],
    'resume': False,
    'test_pipeline': [
        dict(type='LoadImageFromFile'),
        dict(keep_ratio=True, scale=(
            512,
            512,
        ), type='Resize'),
        dict(reduce_zero_label=False, type='LoadAnnotations'),
        dict(type='PackSegInputs'),
    ],
    'train_cfg': dict(max_iters=20000, type='IterBasedTrainLoop', val_interval=2000),
    'train_dataloader': dict(
        batch_size=4,
        dataset=dict(
            data_prefix=dict(img_path='images/train', seg_map_path='masks/train'),
            data_root='my_dataset/',
            metainfo=dict(
                classes=(
                    'background',
                    'chromosome',
                ),
                palette=[
                    [
                        0,
                        0,
                        0,
                    ],
                    [
                        255,
                        255,
                        255,
                    ],
                ]),
            pipeline=[
                dict(type='LoadImageFromFile'),
                dict(reduce_zero_label=False, type='LoadAnnotations'),
                dict(keep_ratio=False, scale=(
                    512,
                    512,
                ), type='Resize'),
                dict(prob=0.5, type='RandomFlip'),
                dict(type='PhotoMetricDistortion'),
                dict(type='PackSegInputs'),
            ],
            type='ChromosomeDataset'),
        num_workers=4,
        persistent_workers=True),
    'train_pipeline': [
        dict(type='LoadImageFromFile'),
        dict(reduce_zero_label=False, type='LoadAnnotations'),
        dict(keep_ratio=False, scale=(
            512,
            512,
        ), type='Resize'),
        dict(prob=0.5, type='RandomFlip'),
        dict(type='PhotoMetricDistortion'),
        dict(type='PackSegInputs'),
    ],
    'tta_model': dict(type='SegTTAModel'),
    'val_cfg': dict(),
    'val_dataloader': dict(
        batch_size=1,
        dataset=dict(
            data_prefix=dict(img_path='images/val', seg_map_path='masks/val'),
            data_root='my_dataset/',
            metainfo=dict(
                classes=(
                    'background',
                    'chromosome',
                ),
                palette=[
                    [
                        0,
                        0,
                        0,
                    ],
                    [
                        255,
                        255,
                        255,
                    ],
                ]),
            pipeline=[
                dict(type='LoadImageFromFile'),
                dict(keep_ratio=True, scale=(
                    512,
                    512,
                ), type='Resize'),
                dict(reduce_zero_label=False, type='LoadAnnotations'),
                dict(type='PackSegInputs'),
            ],
            type='ChromosomeDataset'),
        num_workers=2,
        persistent_workers=True),
    'val_evaluator': dict(
        iou_metrics=[
            'mIoU',
        ], type='IoUMetric'),
    'vis_backends': [
        dict(type='LocalVisBackend'),
    ],
    'visualizer': dict(
        name='visualizer',
        type='SegLocalVisualizer',
        vis_backends=[
            dict(type='LocalVisBackend'),
        ]),
    'work_dir': './work_dirs\\custom_config'
}

# Wrapper class
class SwinSeparator:
    def __init__(self):
        checkpoint_path = "epoch_1.pth"
        cfg = Config(config_dict)
        
        # Cách an toàn nhất: tắt weights_only
        original_load = torch.load
        torch.load = lambda *args, **kwargs: original_load(*args, **{**kwargs, 'weights_only': False})
        
        try:
            self.model = init_model(cfg, checkpoint_path, device='cuda' if torch.cuda.is_available() else 'cpu')
            print("Swin Transformer model loaded successfully!")
        finally:
            torch.load = original_load  # khôi phục lại

    def separate(self, image_path):
        start_time = time.time()
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")
        
        result = inference_model(self.model, image_path)
        pred_mask = result.pred_sem_seg.data[0].cpu().numpy()
        mask = (pred_mask == 1).astype(np.uint8) * 255
        end_time = time.time()

        # Overlay
        overlay = img.copy()
        overlay[mask > 0] = [0, 0, 255]  # đỏ
        overlay = cv2.addWeighted(img, 0.6, overlay, 0.4, 0)

        return mask, overlay, end_time - start_time