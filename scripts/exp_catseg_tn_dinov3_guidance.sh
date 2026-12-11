#!/usr/bin/env bash
# Tracked CAT-Seg training on stage-1 TN with frozen DINOv3 guidance in the head.
#
#   * backbone and dense exit unchanged from the TN run a7baae2: TN (clip-JEPA-fine-tune dd067b2b) epoch 6, qq mode,
#     placement A (EXIT_BLOCK 8, EXIT_TAU 0.07), configs/eva_vitl_336_tn_dinov3_guidance.yaml (_BASE_ = the TN config).
#   * new: every CLIP input view is also read by a frozen DINOv3 ViT-L/16 (LVD-1689M) at 768 x 768 (48 x 48 patch tokens,
#     1024 channels). Zero-initialised 1x1 convs add them to the head's appearance guidance (pooled to 24 x 24, Swin step)
#     and to the decoder's two guidance maps (48 x 48, 96 x 96). No gradient into DINOv3; it is not in the checkpoints.
#     The HiT grouping code of this branch's parent (ce138b2) stays off (GROUP_FEATURES "").
#   * motivation: evals 08 / 37: ~88 % of final errors are already in CLIP's cost volume and shared with DeCLIP; the
#     5k / 10k short run of exactly this setup beat TN (COCO-Stuff 46.79 / 48.26 vs 46.31 / 47.29; ADE150 at 5k 37.60
#     vs 36.71) and HiT run 1 (COCO-Stuff 46.32 / 47.62).
#   * cost: 2.86 s per optimizer step (a7baae2 2.46), peak 15.3 GB; in-training COCO-Stuff eval ~24 min; ~70 h in total.
#   * differs from a7baae2 (TN e6 + A, 40.61 ADE150 bf16) only in the DINOv3 guidance. Recipe identical: COCO-Stuff, bf16
#     AMP, IMS_PER_BATCH 1 x GRAD_ACCUM_STEPS 4, BASE_LR 2e-4, CLIP q/v lr x0.01, MAX_ITER 80000, COCO-Stuff eval every 5000.
#   * final benchmarks: bash scripts/exp_final_eval.sh configs/eva_vitl_336_tn_dinov3_guidance.yaml (the same config).
#   * output: MyRuns-OVSS/<branch>/<commit8>_<slug>/ (set by run_experiment.py); relaunching resumes from the last
#     periodic checkpoint there. Override any config value by appending KEY VALUE pairs to this script's arguments.
#
# Run from the DeCLIP_CATSeg conda env:  conda activate DeCLIP_CATSeg && bash scripts/exp_catseg_tn_dinov3_guidance.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck source=/dev/null
[ -f exp/env.sh ] && source exp/env.sh
export EXP_LAUNCH_SCRIPT="${BASH_SOURCE[0]}"
# this repo's copy of open_clip (CAT-Seg's EVA-CLIP) before the env's editable install
export PYTHONPATH="${REPO_ROOT}/cat_seg/src:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
[ "${CONDA_DEFAULT_ENV:-}" = "DeCLIP_CATSeg" ] || echo "[exp] WARNING: conda env is '${CONDA_DEFAULT_ENV:-none}', expected DeCLIP_CATSeg"

HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0} python run_experiment.py \
--config-file configs/eva_vitl_336_tn_dinov3_guidance.yaml \
--num-gpus 1 \
--dist-url auto \
TEST.AMP_DTYPE bf16 \
"$@"
