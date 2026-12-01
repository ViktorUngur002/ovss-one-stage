#!/usr/bin/env bash
# Tracked CAT-Seg training on stage-1 TN with a HiT-style learned grouping of the cost volume before the head.
#
#   * backbone and dense exit unchanged from the TN run a7baae2: TN (clip-JEPA-fine-tune dd067b2b) epoch 6, qq mode,
#     placement A (EXIT_BLOCK 8, EXIT_TAU 0.07), configs/eva_vitl_336_tn_hit_grouping.yaml (_BASE_ = the TN config).
#   * new: before the head's first layer, the cost volume (cosine of every 24 x 24 cell with every class) is mixed with
#     group scores: learned q/k projections of CLIP's dense features + block-8 tokens (detached, no gradient into CLIP)
#     give an affinity; average linkage merges cells while their mean affinity is >= 0.5 (adaptive group count); HiT's
#     soft weights pool and read back group scores; a learned per-cell gate (0.5 at the start) mixes them with the cell's
#     own scores. Grouping loss (weight 0.4): balanced BCE "same true class" on the affinity, from the training labels.
#   * motivation: evals 08-09 (MyRuns-OVSS/evals): perfect groups before the head would give ADE150 43.1 vs 40.61;
#     untrained borrowed groups 40.78. This run tests whether learned groups close that gap.
#   * differs from a7baae2 (TN e6 + A, 40.61 ADE150 bf16) only in the grouping. Recipe identical: COCO-Stuff, bf16 AMP,
#     IMS_PER_BATCH 1 x GRAD_ACCUM_STEPS 4, BASE_LR 2e-4, CLIP q/v lr x0.01, MAX_ITER 80000, COCO-Stuff eval every 5000.
#   * final benchmarks: bash scripts/exp_final_eval.sh configs/eva_vitl_336_tn_hit_grouping.yaml (the same config).
#   * output: MyRuns-OVSS/<branch>/<commit8>_<slug>/ (set by run_experiment.py); relaunching resumes from the last
#     periodic checkpoint there. Override any config value by appending KEY VALUE pairs to this script's arguments.
#
# Run from the DeCLIP_CATSeg conda env:  conda activate DeCLIP_CATSeg && bash scripts/exp_catseg_tn_hit_grouping.sh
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
--config-file configs/eva_vitl_336_tn_hit_grouping.yaml \
--num-gpus 1 \
--dist-url auto \
TEST.AMP_DTYPE bf16 \
"$@"