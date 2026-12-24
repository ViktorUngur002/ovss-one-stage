"""Paired final evaluation with the frozen, COCO-trained region classifier."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from detectron2.evaluation import DatasetEvaluator


def _nearest(mask, height, width):
    return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)


def _regions(first, second, p, q):
    """Up to four ambiguous connected components with the same ordered pair."""
    a, b, x, y = [_nearest(field, 160, 160) for field in (first, second, p, q)]
    valid = (x > 1e-6) & (y >= .25 * x)
    # Keep large vocabularies distinct, including ADE847 and PC459.
    pairs = a.astype(np.int64) * 65536 + b
    ids, sizes = np.unique(pairs[valid], return_counts=True)
    candidates = []
    for pair in ids[sizes >= 5]:
        binary = (valid & (pairs == pair)).astype(np.uint8)
        _, components, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for k in np.argsort(-stats[1:, 4])[:4] + 1:
            left, top, w, h, area = map(int, stats[k])
            if area < 5:
                continue
            region = components == k
            priority = area ** .35 * float((y[region] / x[region]).mean()) ** 2
            candidates.append((priority, *divmod(int(pair), 65536), left, top, w, h, region))
    return sorted(candidates, key=lambda r: -r[0])[:4]


def _resize(x, side):
    return F.interpolate(x, size=side, mode="bilinear", align_corners=False)


def _encoder(path, names, device):
    import open_clip
    from open_clip import eva_clip

    name = "EVA02-CLIP-L-14-336"
    clip = eva_clip.create_model(model_name=name, pretrained=path, force_custom_clip=True,
                                 precision="amp", device=device).float().eval().requires_grad_(False)
    prompts = ["A photo of a {} in the scene".format(n.split(", ")[0]) for n in names]
    tokens = open_clip.get_tokenizer(name)(prompts).to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        text = torch.cat([clip.encode_text(chunk) for chunk in tokens.split(192)])
    return clip.visual, F.normalize(text.float(), dim=-1)


class PairedEvaluator(DatasetEvaluator):
    """Use two normal dataset evaluators so both runs share view fusion and label mapping."""

    @torch.no_grad()
    def __init__(self, base, reranked, clip_path, names, mean, std):
        self.base, self.reranked = base, reranked
        self.mean, self.std = mean, std
        self.visual, self.text = _encoder(clip_path, names, mean.device)
        params = json.loads(Path(__file__).with_name("crop_rank.json").read_text())
        self.mu, self.sd, self.weight, self.bias = [
            torch.tensor(params[k], dtype=torch.float32) for k in ("mean", "scale", "weight", "bias")
        ]

    def reset(self):
        self.base.reset()
        self.reranked.reset()

    def _switches(self, image, scores):
        # Use max twice to preserve the original argmax tie-breaking.
        p, first = scores.max(0)
        scores.scatter_(0, first[None], -1.)
        try:
            q, second = scores.max(0)
        finally:
            scores.scatter_(0, first[None], p[None])
        first, second = [z.cpu().numpy().astype(np.uint16) for z in (first, second)]
        p, q = [z.float().cpu().numpy() for z in (p, q)]
        height, width = first.shape
        image = _resize(image.to(self.mean.device).float()[None], 640)
        regions, crops = [], []
        for _, a, b, x, y, w, h, coarse in _regions(first, second, p, q):
            mask = _nearest(coarse.astype(np.uint8), height, width).astype(bool)
            mask &= (first == a) & (second == b) & (q >= .25 * p) & (p > 1e-6)
            if mask.sum() < 4:
                continue
            pad = max(2, int(.18 * max(w, h)))
            ys = slice(4 * max(0, y - pad), 4 * min(160, y + h + pad))
            xs = slice(4 * max(0, x - pad), 4 * min(160, x + w + pad))
            patch = image[:, :, ys, xs]
            hidden = _nearest(coarse.astype(np.uint8), 640, 640)[ys, xs]
            hidden = torch.as_tensor(hidden, device=patch.device).bool()
            context = torch.where(hidden[None, None], self.mean, patch)
            crops.extend([_resize(patch, 336), _resize(context, 336)])

            pa, pb = p[mask], q[mask]
            gap = np.log(pa.clip(1e-7) / pb.clip(1e-7))
            geometry = [gap.mean(), gap.std(), pa.mean(), pb.mean(), np.log(mask.mean() + 1e-7),
                        coarse.sum() / (w * h), np.log(w / h),
                        np.log((1 + (first == b).sum()) / (1 + (first == a).sum()))]
            regions.append((a, b, mask, gap, geometry))
        if not regions:
            return []

        with torch.autocast("cuda", dtype=torch.bfloat16):
            features = self.visual((torch.cat(crops) - self.mean) / self.std)
        similarity = (F.normalize(features.float(), dim=-1) @ self.text.T).cpu().numpy()
        rows = []
        for i, (a, b, _, _, geometry) in enumerate(regions):
            crop, context = similarity[2*i:2*i+2]
            vote = crop[b] - crop[a]
            background = context[b] - context[a]
            rows.append(geometry + [vote, background, vote - background,
                                    crop[b] - crop.max(), crop[a] - crop.max(),
                                    (crop > crop[b]).mean(), (crop > crop[a]).mean()])
        values = torch.from_numpy(np.asarray(rows, dtype=np.float32))
        z = ((values - self.mu) / self.sd).clamp(-5, 5) @ self.weight + self.bias
        switches = []
        for i, (_, b, mask, gap, _) in enumerate(regions):
            if rows[i][8] <= 0:
                continue
            change = (z[i].item() + gap.mean() - gap > .1) & (gap <= np.log(2.))
            if change.any():
                mask[mask] = change
                switches.append((b, torch.as_tensor(mask, device=scores.device)))
        return switches

    @torch.no_grad()
    def process(self, inputs, outputs):
        self.base.process(inputs, outputs)
        with torch.autocast("cuda", enabled=False):
            for item, result in zip(inputs, outputs):
                scores = result["sem_seg"]
                # Both evaluators take argmax. Mark only accepted pixels, then restore
                # the original probabilities without duplicating the full score tensor.
                changed = []
                try:
                    for label, mask in self._switches(item["image"], scores):
                        changed.append((label, mask, scores[label, mask]))
                        scores[label, mask] = 2.
                    self.reranked.process([item], [result])
                finally:
                    for label, mask, previous in changed:
                        scores[label, mask] = previous

    def evaluate(self):
        results = self.base.evaluate()
        second = self.reranked.evaluate()
        if not results:
            return results
        metrics = results["sem_seg"]
        metrics["crop_mIoU"] = second["sem_seg"]["mIoU"]
        metrics["crop_delta"] = metrics["crop_mIoU"] - metrics["mIoU"]
        return results
