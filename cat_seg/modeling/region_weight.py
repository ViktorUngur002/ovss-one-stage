"""Per-crop inverse-square-root weighting for the first 4,000 optimizer steps."""
import cv2
import numpy as np
import torch


def strength(step):
    return min(1.0, max(0.0, (4000 - step) / 3000.0))


def region_weights(targets, ignore, step):
    """Return [batch, height, width, 1] pixel weights or None for uniform weighting."""
    alpha = strength(step)
    if alpha == 0:
        return None
    batch = []
    for labels in targets.detach().cpu().numpy():
        valid = labels != ignore
        area = np.ones(labels.shape, dtype=np.int64)
        for cls in np.unique(labels[valid]):
            mask = labels == cls
            _, ids, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
            area[mask] = stats[ids[mask], cv2.CC_STAT_AREA]
        # Unit mean on valid pixels. Preserve the all-negative loss on void pixels.
        weight = valid / np.sqrt(area)
        weight *= valid.sum() / max(1e-9, weight.sum())
        weight[~valid] = 1.
        batch.append((1. + alpha * (weight - 1.)).astype(np.float32))
    return torch.from_numpy(np.stack(batch)).unsqueeze(-1)
