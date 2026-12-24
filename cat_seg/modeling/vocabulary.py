"""COCO crop-level vocabulary sampling and inverse-probability-weighted BCE."""

import torch
from torch.nn import functional as F


def sample_vocabulary(targets, num_classes, ignore, sizes, generator):
    """Draw a shared subset for a microbatch, keeping every annotated class.

    Operate on the CPU before moving labels to the accelerator. Always leave
    room for at least one negative if there are any, so inclusion is nonzero.
    """
    valid = targets != ignore
    present = torch.bincount(targets[valid].long(), minlength=num_classes) > 0
    if len(present) != num_classes:
        raise ValueError("Target outside the training vocabulary")
    absent = (~present).nonzero(as_tuple=True)[0]
    size = sizes[torch.randint(len(sizes), (), generator=generator).item()]
    keep = min(num_classes, max(size, num_classes - len(absent) + 1))
    if keep == num_classes:
        return torch.arange(num_classes), targets, torch.ones(num_classes)

    n = keep - (num_classes - len(absent))
    subset = present.clone()
    subset[absent[torch.randperm(len(absent), generator=generator)[:n]]] = True
    ids = subset.nonzero(as_tuple=True)[0]
    weight = torch.ones(keep)
    weight[~present[ids]] = len(absent) / n
    lookup = torch.full((num_classes,), ignore, dtype=torch.long)
    lookup[ids] = torch.arange(keep)
    mapped = torch.full_like(targets, ignore, dtype=torch.long)
    mapped[valid] = lookup[targets[valid].long()]
    return ids, mapped, weight


def segmentation_bce(logits, targets, ignore, full_count, weights=None):
    """Keep the upstream loss scale and its all-negative target on ignored pixels."""
    valid = targets != ignore
    logits = logits.permute(0, 2, 3, 1)
    one_hot = torch.zeros(logits.shape, device=logits.device, dtype=torch.float32)
    one_hot[valid] = F.one_hot(targets[valid].long(), num_classes=logits.shape[-1]).float()
    if weights is None:
        return F.binary_cross_entropy_with_logits(logits, one_hot)
    loss = F.binary_cross_entropy_with_logits(logits, one_hot, weight=weights, reduction="sum")
    return loss / (targets.numel() * full_count)
