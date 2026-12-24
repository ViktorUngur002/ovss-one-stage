# -*- coding: utf-8 -*-
# Copyright (c) Facebook, Inc. and its affiliates.
from detectron2.config import CfgNode as CN


def add_cat_seg_config(cfg):
    """
    Add config for MASK_FORMER.
    """
    # data config
    # select the dataset mapper
    cfg.INPUT.DATASET_MAPPER_NAME = "mask_former_semantic"

    cfg.DATASETS.VAL_ALL = ("coco_2017_val_all_stuff_sem_seg",)

    # Color augmentation
    cfg.INPUT.COLOR_AUG_SSD = False
    # We retry random cropping until no single category in semantic segmentation GT occupies more
    # than `SINGLE_CATEGORY_MAX_AREA` part of the crop.
    cfg.INPUT.CROP.SINGLE_CATEGORY_MAX_AREA = 1.0
    # Pad image and segmentation GT in dataset mapper.
    cfg.INPUT.SIZE_DIVISIBILITY = -1

    # solver config
    # weight decay on embedding
    cfg.SOLVER.WEIGHT_DECAY_EMBED = 0.0
    # optimizer
    cfg.SOLVER.OPTIMIZER = "ADAMW"
    cfg.SOLVER.BACKBONE_MULTIPLIER = 0.1

    # mask_former model config
    cfg.MODEL.MASK_FORMER = CN()

    # Sometimes `backbone.size_divisibility` is set to 0 for some backbone (e.g. ResNet)
    # you can use this config to override
    cfg.MODEL.MASK_FORMER.SIZE_DIVISIBILITY = 32

    # swin transformer backbone
    cfg.MODEL.SWIN = CN()
    cfg.MODEL.SWIN.PRETRAIN_IMG_SIZE = 224
    cfg.MODEL.SWIN.PATCH_SIZE = 4
    cfg.MODEL.SWIN.EMBED_DIM = 96
    cfg.MODEL.SWIN.DEPTHS = [2, 2, 6, 2]
    cfg.MODEL.SWIN.NUM_HEADS = [3, 6, 12, 24]
    cfg.MODEL.SWIN.WINDOW_SIZE = 7
    cfg.MODEL.SWIN.MLP_RATIO = 4.0
    cfg.MODEL.SWIN.QKV_BIAS = True
    cfg.MODEL.SWIN.QK_SCALE = None
    cfg.MODEL.SWIN.DROP_RATE = 0.0
    cfg.MODEL.SWIN.ATTN_DROP_RATE = 0.0
    cfg.MODEL.SWIN.DROP_PATH_RATE = 0.3
    cfg.MODEL.SWIN.APE = False
    cfg.MODEL.SWIN.PATCH_NORM = True
    cfg.MODEL.SWIN.OUT_FEATURES = ["res2", "res3", "res4", "res5"]

    # zero shot config
    cfg.MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON = "datasets/ADE20K_2021_17_01/ADE20K_847.json"
    cfg.MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON = "datasets/ADE20K_2021_17_01/ADE20K_847.json"
    cfg.MODEL.SEM_SEG_HEAD.TRAIN_CLASS_INDEXES = "datasets/coco/coco_stuff/split/seen_indexes.json"
    cfg.MODEL.SEM_SEG_HEAD.TEST_CLASS_INDEXES = "datasets/coco/coco_stuff/split/unseen_indexes.json"

    cfg.MODEL.SEM_SEG_HEAD.CLIP_PRETRAINED = "ViT-B/16"

    cfg.MODEL.PROMPT_ENSEMBLE = False
    cfg.MODEL.PROMPT_ENSEMBLE_TYPE = "single"

    cfg.MODEL.CLIP_PIXEL_MEAN = [122.7709383, 116.7460125, 104.09373615]
    cfg.MODEL.CLIP_PIXEL_STD = [68.5005327, 66.6321579, 70.3231630]
    # three styles for clip classification, crop, mask, cropmask

    cfg.MODEL.SEM_SEG_HEAD.TEXT_GUIDANCE_DIM = 512
    cfg.MODEL.SEM_SEG_HEAD.TEXT_GUIDANCE_PROJ_DIM = 128
    cfg.MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_DIM = 512
    cfg.MODEL.SEM_SEG_HEAD.APPEARANCE_GUIDANCE_PROJ_DIM = 128

    cfg.MODEL.SEM_SEG_HEAD.DECODER_DIMS = [64, 32]
    cfg.MODEL.SEM_SEG_HEAD.DECODER_GUIDANCE_DIMS = [256, 128]
    cfg.MODEL.SEM_SEG_HEAD.DECODER_GUIDANCE_PROJ_DIMS = [32, 16]

    cfg.MODEL.SEM_SEG_HEAD.NUM_LAYERS = 4
    cfg.MODEL.SEM_SEG_HEAD.NUM_HEADS = 4
    cfg.MODEL.SEM_SEG_HEAD.HIDDEN_DIMS = 128
    cfg.MODEL.SEM_SEG_HEAD.POOLING_SIZES = [6, 6]
    cfg.MODEL.SEM_SEG_HEAD.FEATURE_RESOLUTION = [24, 24]
    cfg.MODEL.SEM_SEG_HEAD.WINDOW_SIZES = 12
    cfg.MODEL.SEM_SEG_HEAD.ATTENTION_TYPE = "linear"

    cfg.MODEL.SEM_SEG_HEAD.PROMPT_DEPTH = 0
    cfg.MODEL.SEM_SEG_HEAD.PROMPT_LENGTH = 0
    cfg.SOLVER.CLIP_MULTIPLIER = 0.01

    cfg.MODEL.SEM_SEG_HEAD.CLIP_FINETUNE = "attention"
    cfg.MODEL.SEM_SEG_HEAD.CACHE_DIR = None
    # EVA dense exit (cat_seg_model.py): attention of DeCLIP's decoupled last block, "csa" (authors' release) or
    # "qq" (stage-1 checkpoints)
    cfg.MODEL.SEM_SEG_HEAD.DENSE_MODE = "csa"
    # placement A of stage 1: EXIT_BLOCK > 0 replaces the last block's attention by softmax(cos(g_i, g_j) / EXIT_TAU),
    # g = patch tokens after that block, no gradient through it (0 = upstream)
    cfg.MODEL.SEM_SEG_HEAD.EXIT_BLOCK = 0
    cfg.MODEL.SEM_SEG_HEAD.EXIT_TAU = 0.07
    # placement B of stage 1: POST_BLOCK > 0 replaces each finished dense feature by the softmax(cos(g_i, g_j) / POST_TAU)
    # weighted mean of the unit-length features, g = patch tokens after that block; the weights get no gradient (0 = upstream)
    cfg.MODEL.SEM_SEG_HEAD.POST_BLOCK = 0
    cfg.MODEL.SEM_SEG_HEAD.POST_TAU = 0.1

    # HiT-style learned grouping on the cost volume before the head (arXiv 2611.22962). "" = off (upstream);
    # "dense" = group on CLIP's final dense features, "dense_b8" = dense + the patch tokens after block 8 (layer_indexes[0])
    cfg.MODEL.SEM_SEG_HEAD.GROUP_FEATURES = ""
    # width of the learned query/key projections that give the affinity S_ij = (q_i.k_j + q_j.k_i) / 2
    cfg.MODEL.SEM_SEG_HEAD.GROUP_PROJ_DIM = 256
    # average linkage keeps merging two groups while their mean affinity is >= this (S is in [-1, 1])
    cfg.MODEL.SEM_SEG_HEAD.GROUP_THRESHOLD = 0.5
    # temperature of HiT's soft group weights A_ig = softmax_g(mean affinity of cell i to group g / GROUP_TR)
    cfg.MODEL.SEM_SEG_HEAD.GROUP_TR = 0.05
    # grouping loss: BCE on sigmoid((S_ij - GROUP_THRESHOLD) / GROUP_LOSS_TB), target = same true class; weight 0 = off
    cfg.MODEL.SEM_SEG_HEAD.GROUP_LOSS_WEIGHT = 1.0
    cfg.MODEL.SEM_SEG_HEAD.GROUP_LOSS_TB = 0.1
    # share of the group score in each cell's new cost: < 0 = learned per-cell gate starting at 0.5 (run 91d55e3);
    # 0..1 = the same fixed share for every cell, no gate (eval 09's setting: perfect groups +2.5 at 0.5)
    cfg.MODEL.SEM_SEG_HEAD.GROUP_MIX = -1.0
    # > 0: cut every input to exactly this many groups instead of GROUP_THRESHOLD (a stable count while the affinity
    # drifts in training; the loss still uses GROUP_THRESHOLD as its decision point). 0 = threshold cut
    cfg.MODEL.SEM_SEG_HEAD.GROUP_COUNT = 0
    # frozen DINOv3 ViT-L/16 patch features of each CLIP input enlarged to 768 x 768 (48 x 48 tokens, 8 px of a 384 crop),
    # added through zero-initialised 1x1 convs (so training starts exactly as upstream) to the aggregation's appearance
    # guidance (pooled to 24 x 24) and to the upsampling decoder's two guidance maps (48 x 48, 96 x 96).
    # Value = path to the DINOv3 weights; "" = off (upstream). DINO_CODE_DIR = clone of facebookresearch/dinov3
    cfg.MODEL.SEM_SEG_HEAD.DINO_GUIDANCE = ""
    cfg.MODEL.SEM_SEG_HEAD.DINO_CODE_DIR = "/home/viktor/MasterDisertatie/Code/dinov3"
    # Empty sizes keep every class. Sampling is restricted to training.
    cfg.MODEL.SEM_SEG_HEAD.VOCAB_SIZES = []
    cfg.MODEL.SEM_SEG_HEAD.REGION_CURRICULUM = False

    cfg.TEST.SLIDING_WINDOW = False
    # Only used by the paired final evaluator. Empty path disables it.
    cfg.TEST.CROP_RERANK_CLIP = ""
    # autocast for every evaluation (eval-only and in-training): "" = fp32 as upstream, "fp16" or "bf16"
    # (no TF32 on AMD, fp32 inference is slow; fp16 gave the same ADE150 mIoU as fp32)
    cfg.TEST.AMP_DTYPE = ""
    # micro-batches of IMS_PER_BATCH images whose gradients are summed before one optimizer step
    # (1 = upstream). Needs SOLVER.AMP.ENABLED; CAT-Seg has no BatchNorm, so this equals the larger batch.
    cfg.SOLVER.GRAD_ACCUM_STEPS = 1
    # autocast dtype of AMP training, "float16" (detectron2's default) or "bfloat16". fp16 overflowed in the CAT-Seg
    # decoder (decoder1 first conv reaches ~1.8e4 at step 10k, fp16 max 65504) -> NaN loss; bf16 has fp32's range.
    cfg.SOLVER.AMP.PRECISION = "float16"
