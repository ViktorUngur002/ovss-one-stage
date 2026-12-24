# Copyright (c) Facebook, Inc. and its affiliates.
from typing import Tuple

import sys
import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.data import MetadataCatalog
from detectron2.modeling import META_ARCH_REGISTRY, build_backbone, build_sem_seg_head
from detectron2.modeling.backbone import Backbone
from detectron2.modeling.postprocessing import sem_seg_postprocess
from detectron2.structures import ImageList
from detectron2.utils.events import get_event_storage
from detectron2.utils.memory import _ignore_torch_cuda_oom

from einops import rearrange
from .modeling.vocabulary import sample_vocabulary, segmentation_bce
from .modeling.region_weight import region_weights

def grid_labels(targets, n_cells, ignore_value, num_classes):
    """True class of every cell of the CLIP grid, (B, n): the class covering most of the cell, ignore_value if real
    classes cover less than half of it. targets (B, H, W) with ignore_value on unlabelled pixels."""
    side = int(n_cells ** 0.5)
    t = targets.clone()
    t[t == ignore_value] = num_classes
    frac = F.adaptive_avg_pool2d(F.one_hot(t, num_classes + 1).permute(0, 3, 1, 2).float(), side)[:, :num_classes]
    lab = frac.argmax(1)
    lab[frac.sum(1) < 0.5] = ignore_value
    return lab.flatten(1)


def grouping_loss(S, labels, threshold, tb, ignore_value):
    """Balanced BCE on the learned affinity S (B, n, n): two cells of the same true class should merge (affinity above
    the threshold), two cells of different classes should not; pairs with an unlabelled cell are skipped."""
    valid = labels != ignore_value
    pair = valid[:, :, None] & valid[:, None, :] & ~torch.eye(S.shape[1], dtype=torch.bool, device=S.device)
    same = labels[:, :, None] == labels[:, None, :]
    bce = F.binary_cross_entropy_with_logits((S.float() - threshold) / tb, same.float(), reduction="none")
    terms = [bce[m].mean() for m in (pair & same, pair & ~same) if m.any()]
    return sum(terms) / len(terms) if terms else S.sum() * 0

@META_ARCH_REGISTRY.register()
class CATSeg(nn.Module):
    @configurable
    def __init__(
        self,
        *,
        backbone: Backbone,
        sem_seg_head: nn.Module,
        size_divisibility: int,
        pixel_mean: Tuple[float],
        pixel_std: Tuple[float],
        clip_pixel_mean: Tuple[float],
        clip_pixel_std: Tuple[float],
        train_class_json: str,
        test_class_json: str,
        sliding_window: bool,
        clip_finetune: str,
        backbone_multiplier: float,
        clip_pretrained: str,
        dense_mode: str = "csa",
        exit_block: int = 0,
        exit_tau: float = 0.07,
        post_block: int = 0,
        post_tau: float = 0.1,
        group_features: str = "",
        group_threshold: float = 0.5,
        group_loss_weight: float = 1.0,
        group_loss_tb: float = 0.1,
        dino_guidance: str = "",
        dino_code_dir: str = "",
        vocab_sizes=(),
        vocab_seed=0,
        region_curriculum=False,
    ):
        """
        Args:
            sem_seg_head: a module that predicts semantic segmentation from backbone features
        """
        super().__init__()
        self.backbone = backbone
        self.sem_seg_head = sem_seg_head
        if size_divisibility < 0:
            size_divisibility = self.backbone.size_divisibility
        self.size_divisibility = size_divisibility

        self.register_buffer("pixel_mean", torch.Tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor(pixel_std).view(-1, 1, 1), False)
        self.register_buffer("clip_pixel_mean", torch.Tensor(clip_pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("clip_pixel_std", torch.Tensor(clip_pixel_std).view(-1, 1, 1), False)
        
        self.train_class_json = train_class_json
        self.test_class_json = test_class_json
        self.clip_finetune = clip_finetune
      
        self.sliding_window = sliding_window
        self.clip_resolution = (384, 384) if clip_pretrained == "ViT-B/16" or clip_pretrained =="EVA02-CLIP-B-16" else (336, 336)
        self.proj_dim = 768 if clip_pretrained == "ViT-B/16" or clip_pretrained =="EVA02-CLIP-B-16" else 1024
        self.upsample1 = nn.ConvTranspose2d(self.proj_dim, 256, kernel_size=2, stride=2)
        self.upsample2 = nn.ConvTranspose2d(self.proj_dim, 128, kernel_size=4, stride=4)
        self.layer_indexes = [3, 7] if clip_pretrained == "ViT-B/16" or clip_pretrained =="EVA02-CLIP-B-16" else [7, 15] 
        self.layers = []
        self.clip_name=clip_pretrained
        self.dense_kwargs = dict(mode=dense_mode, exit_block=exit_block, exit_tau=exit_tau,
                                 post_block=post_block, post_tau=post_tau)
        self.group_features = group_features
        self.vocab_sizes = tuple(vocab_sizes)
        self.region_curriculum = region_curriculum
        if self.vocab_sizes:
            if group_features:
                raise ValueError("Vocabulary sampling is incompatible with HiT loss")
            if not all(0 < k <= sem_seg_head.num_classes for k in self.vocab_sizes):
                raise ValueError("Invalid training vocabulary sizes")
            # Independent of initialization, data sampling and visual augmentations.
            self.vocab_rng = torch.Generator().manual_seed(vocab_seed)
        self.group_threshold = group_threshold
        self.group_loss_weight = group_loss_weight
        self.group_loss_tb = group_loss_tb
        self.dino = None
        if dino_guidance:
            sys.path.insert(0, dino_code_dir)
            from dinov3.hub.backbones import dinov3_vitl16
            dino = dinov3_vitl16(pretrained=True, weights=dino_guidance).eval()
            for p in dino.parameters():
                p.requires_grad = False
            object.__setattr__(self, "dino", dino)      # plain attribute: not trained, not in the checkpoints
        self.frozen_backbone(clip_finetune)
        for l in self.layer_indexes:
            if 'eva' in self.clip_name.lower():
                self.sem_seg_head.predictor.clip_model.visual.blocks[l].register_forward_hook(lambda m, _, o: self.layers.append(o))
            else:
                self.sem_seg_head.predictor.clip_model.visual.transformer.resblocks[l].register_forward_hook(lambda m, _, o: self.layers.append(o))


    @classmethod
    def from_config(cls, cfg):
        backbone = None
        sem_seg_head = build_sem_seg_head(cfg, None)
        
        return {
            "backbone": backbone,
            "sem_seg_head": sem_seg_head,
            "size_divisibility": cfg.MODEL.MASK_FORMER.SIZE_DIVISIBILITY,
            "pixel_mean": cfg.MODEL.PIXEL_MEAN,
            "pixel_std": cfg.MODEL.PIXEL_STD,
            "clip_pixel_mean": cfg.MODEL.CLIP_PIXEL_MEAN,
            "clip_pixel_std": cfg.MODEL.CLIP_PIXEL_STD,
            "train_class_json": cfg.MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON,
            "test_class_json": cfg.MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON,
            "sliding_window": cfg.TEST.SLIDING_WINDOW,
            "clip_finetune": cfg.MODEL.SEM_SEG_HEAD.CLIP_FINETUNE,
            "backbone_multiplier": cfg.SOLVER.BACKBONE_MULTIPLIER,
            "clip_pretrained": cfg.MODEL.SEM_SEG_HEAD.CLIP_PRETRAINED,
            "dense_mode": cfg.MODEL.SEM_SEG_HEAD.DENSE_MODE,
            "exit_block": cfg.MODEL.SEM_SEG_HEAD.EXIT_BLOCK,
            "exit_tau": cfg.MODEL.SEM_SEG_HEAD.EXIT_TAU,
            "post_block": cfg.MODEL.SEM_SEG_HEAD.POST_BLOCK,
            "post_tau": cfg.MODEL.SEM_SEG_HEAD.POST_TAU,
            "group_features": cfg.MODEL.SEM_SEG_HEAD.GROUP_FEATURES,
            "group_threshold": cfg.MODEL.SEM_SEG_HEAD.GROUP_THRESHOLD,
            "group_loss_weight": cfg.MODEL.SEM_SEG_HEAD.GROUP_LOSS_WEIGHT,
            "group_loss_tb": cfg.MODEL.SEM_SEG_HEAD.GROUP_LOSS_TB,
            "dino_guidance": cfg.MODEL.SEM_SEG_HEAD.DINO_GUIDANCE,
            "dino_code_dir": cfg.MODEL.SEM_SEG_HEAD.DINO_CODE_DIR,
            "vocab_sizes": cfg.MODEL.SEM_SEG_HEAD.VOCAB_SIZES,
            "region_curriculum": cfg.MODEL.SEM_SEG_HEAD.REGION_CURRICULUM,
            "vocab_seed": cfg.SEED if cfg.SEED >= 0 else torch.initial_seed(),
        }

    def dino_guidance(self, images, features):
        """images (B, 3, h, w) normalised with pixel_mean / pixel_std (ImageNet), the view CLIP sees -> DINOv3 patch features
        of that view squashed to 768 x 768, (B, 1024, 48, 48), put first in features so the predictor's reversed guidance
        list ends with it. No gradient. Nothing changes when DINO_GUIDANCE is off."""
        if self.dino is None:
            return features
        if next(self.dino.parameters()).device != images.device:
            self.dino.to(images.device)
        with torch.no_grad():
            x = F.interpolate(images.float(), size=(768, 768), mode="bilinear", align_corners=False)
            f = self.dino.forward_features(x)["x_norm_patchtokens"]
        return {"dino": rearrange(f, "B (H W) C -> B C H W", H=48).float(), **features}

    @property
    def device(self):
        return self.pixel_mean.device
    

    def grouping_features(self, image_features):
        """(B, 576, D) features the grouping looks at, detached so that its loss never reaches CLIP: CLIP's dense
        features, plus for "dense_b8" the patch tokens after block 8 (self.layers[0]); each part unit-length so that
        neither dominates by size. None when grouping is off."""
        if not self.group_features:
            return None
        assert 'eva' in self.clip_name.lower(), "grouping features are implemented for EVA-CLIP only"
        parts = [image_features]
        if self.group_features == "dense_b8":
            parts.append(self.layers[0][:, 1:, :])
        return torch.cat([F.normalize(p.float(), dim=-1) for p in parts], dim=-1).detach()

    def forward(self, batched_inputs):
        """
        Args:
            batched_inputs: a list, batched outputs of :class:`DatasetMapper`.
                Each item in the list contains the inputs for one image.
                For now, each item in the list is a dict that contains:
                   * "image": Tensor, image in (C, H, W) format.
                   * "instances": per-region ground truth
                   * Other information that's included in the original dicts, such as:
                     "height", "width" (int): the output resolution of the model (may be different
                     from input resolution), used in inference.
        Returns:
            list[dict]:
                each dict has the results for one image. The dict contains the following keys:

                * "sem_seg":
                    A Tensor that represents the
                    per-pixel segmentation prediced by the head.
                    The prediction has shape KxHxW that represents the logits of
                    each class for each pixel.
        """
        
        images = [x["image"].to(self.device) for x in batched_inputs]
        if not self.training and self.sliding_window:
            return self.inference_sliding_window(batched_inputs)
        clip_images = [(x - self.clip_pixel_mean) / self.clip_pixel_std for x in images]
        clip_images = ImageList.from_tensors(clip_images, self.size_divisibility)
        self.layers = []
        clip_images_resized = F.interpolate(clip_images.tensor, size=self.clip_resolution, mode='bilinear', align_corners=False)
        if 'eva' in self.clip_name.lower():
           clip_features= self.sem_seg_head.predictor.clip_model.encode_dense(clip_images_resized,
                                                                                normalize=True,
                                                                                keep_shape=False,
                                                                                **self.dense_kwargs) # bs, N, C
           image_features=clip_features
        else:
            clip_features = self.sem_seg_head.predictor.clip_model.encode_image(clip_images_resized, dense=True)
            image_features = clip_features[:, 1:, :]
        # CLIP ViT features for guidance
        res3 = rearrange(image_features, "B (H W) C -> B C H W", H=24)
        if 'eva' in self.clip_name.lower():
            res4 = rearrange(self.layers[0][:, 1:, :], "B (H W) C -> B C H W", H=24)
            res5 = rearrange(self.layers[1][:, 1:, :], "B (H W) C -> B C H W", H=24)
        else:
            res4 = rearrange(self.layers[0][1:, :, :], "(H W) B C -> B C H W", H=24)
            res5 = rearrange(self.layers[1][1:, :, :], "(H W) B C -> B C H W", H=24)
        res4 = self.upsample1(res4)
        res5 = self.upsample2(res5)
        features = {'res5': res5, 'res4': res4, 'res3': res3}
        if self.dino is not None:
            dino_in = ImageList.from_tensors([(x - self.pixel_mean) / self.pixel_std for x in images], self.size_divisibility)
            features = self.dino_guidance(dino_in.tensor, features)
        ids = weights = None
        if self.training:
            targets = torch.stack([x["sem_seg"] for x in batched_inputs])
            # Compute component areas on the augmented crop before remapping the classes.
            pixel_weights = None
            if self.region_curriculum:
                step = get_event_storage().iter
                pixel_weights = region_weights(targets, self.sem_seg_head.ignore_value, step)
            if self.vocab_sizes:
                ids, targets, weights = sample_vocabulary(
                    targets.cpu(), self.sem_seg_head.num_classes, self.sem_seg_head.ignore_value,
                    self.vocab_sizes, self.vocab_rng,
                )
                ids, weights = ids.to(self.device), weights.to(self.device)
            if pixel_weights is not None:
                # [B,H,W,1] times [K] preserves both region and negative-sampling weights.
                pixel_weights = pixel_weights.to(self.device)
                weights = pixel_weights if weights is None else pixel_weights * weights
            targets = targets.to(self.device)
        outputs = self.sem_seg_head(clip_features, features, gt_cls=ids,
                                    group_feats=self.grouping_features(image_features))
        if self.training:
            outputs = F.interpolate(outputs, size=(targets.shape[-2], targets.shape[-1]), mode="bilinear", align_corners=False)
            num_classes = outputs.shape[1]
            loss = segmentation_bce(outputs, targets, self.sem_seg_head.ignore_value,
                                    self.sem_seg_head.num_classes, weights)
            losses = {"loss_sem_seg" : loss}
            if self.group_features and self.group_loss_weight > 0:
                S = self.sem_seg_head.predictor.transformer.grouping.last_affinity
                labels = grid_labels(targets, S.shape[1], self.sem_seg_head.ignore_value, num_classes)
                losses["loss_group"] = self.group_loss_weight * grouping_loss(
                    S, labels, self.group_threshold, self.group_loss_tb, self.sem_seg_head.ignore_value)
            return losses
        else:
            outputs = outputs.sigmoid()
            image_size = clip_images.image_sizes[0]
            height = batched_inputs[0].get("height", image_size[0])
            width = batched_inputs[0].get("width", image_size[1])
            output = sem_seg_postprocess(outputs[0], image_size, height, width)
            processed_results = [{'sem_seg': output}]
            return processed_results

    @torch.no_grad()
    def inference_sliding_window(self, batched_inputs, kernel=384, overlap=0.333, out_res=[640, 640]):
        images = [x["image"].to(self.device, dtype=torch.float32) for x in batched_inputs]
        stride = int(kernel * (1 - overlap))
        unfold = nn.Unfold(kernel_size=kernel, stride=stride)
        fold = nn.Fold(out_res, kernel_size=kernel, stride=stride)
        image = F.interpolate(images[0].unsqueeze(0), size=out_res, mode='bilinear', align_corners=False).squeeze()
        image = rearrange(unfold(image), "(C H W) L-> L C H W", C=3, H=kernel)
        global_image = F.interpolate(images[0].unsqueeze(0), size=(kernel, kernel), mode='bilinear', align_corners=False)
        image = torch.cat((image, global_image), dim=0)
        images = (image - self.pixel_mean) / self.pixel_std
        clip_images = (image - self.clip_pixel_mean) / self.clip_pixel_std
        clip_images = F.interpolate(clip_images, size=self.clip_resolution, mode='bilinear', align_corners=False, )
        self.layers = []
        if 'eva' in self.clip_name.lower():
           clip_features= self.sem_seg_head.predictor.clip_model.encode_dense(clip_images,
                                                                                normalize=True,
                                                                                keep_shape=False,
                                                                                **self.dense_kwargs) # bs, N, C
           image_features=clip_features
        else:
            clip_features = self.sem_seg_head.predictor.clip_model.encode_image(clip_images, dense=True)
            image_features = clip_features[:, 1:, :]
        # CLIP ViT features for guidance
        res3 = rearrange(image_features, "B (H W) C -> B C H W", H=24)
        if 'eva' in self.clip_name.lower():
            res4 = rearrange(self.layers[0][:, 1:, :], "B (H W) C -> B C H W", H=24)
            res5 = rearrange(self.layers[1][:, 1:, :], "B (H W) C -> B C H W", H=24)
        else:
            res4 = rearrange(self.layers[0][1:, :, :], "(H W) B C -> B C H W", H=24)
            res5 = rearrange(self.layers[1][1:, :, :], "(H W) B C -> B C H W", H=24)
        res4 = self.upsample1(res4)
        res5 = self.upsample2(res5)
        features = self.dino_guidance(images, {'res5': res5, 'res4': res4, 'res3': res3,})
        outputs = self.sem_seg_head(clip_features, features, group_feats=self.grouping_features(image_features))
        outputs = F.interpolate(outputs, size=kernel, mode="bilinear", align_corners=False)
        outputs = outputs.sigmoid()
        global_output = outputs[-1:]
        global_output = F.interpolate(global_output, size=out_res, mode='bilinear', align_corners=False,)
        outputs = outputs[:-1]
        outputs = fold(outputs.flatten(1).T) / fold(unfold(torch.ones([1] + out_res, device=self.device)))
        outputs = (outputs + global_output) / 2.
        height = batched_inputs[0].get("height", out_res[0])
        width = batched_inputs[0].get("width", out_res[1])
        output = sem_seg_postprocess(outputs[0], out_res, height, width)
        return [{'sem_seg': output}]
    
    def frozen_backbone(self,clip_finetune):
        if 'eva' in self.clip_name.lower():
            for name, params in self.sem_seg_head.predictor.clip_model.named_parameters():
                if 'visual.blocks' in name:
                    if "attn" in name:
                        params.requires_grad = True if "q_proj" in name or "v_proj" in name else False
                    else:
                        params.requires_grad = False
                elif 'text.transformer' in name:
                    if 'resblocks' in name:
                        params.requires_grad = True if "in_proj_weight" in name else False
                    else:
                        params.requires_grad = False
                else:
                    params.requires_grad = False
        else:
            for name, params in self.sem_seg_head.predictor.clip_model.named_parameters():
                if "transformer" in name:
                    if clip_finetune == "prompt":
                        params.requires_grad = True if "prompt" in name else False
                    elif clip_finetune == "attention":
                        if "attn" in name:
                            # QV fine-tuning for attention blocks
                            params.requires_grad = True if "q_proj" in name or "v_proj" in name else False
                        elif "position" in name:
                            params.requires_grad = True
                        else:
                            params.requires_grad = False
                    elif clip_finetune == "full":
                        params.requires_grad = True
                    else:
                        params.requires_grad = False
                else:
                    params.requires_grad = False
