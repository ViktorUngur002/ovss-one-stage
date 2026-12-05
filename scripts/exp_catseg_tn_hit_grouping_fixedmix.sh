#!/usr/bin/env bash
# Tracked CAT-Seg training on stage-1 TN with a HiT-style learned grouping before the head, run 2: fixed mix, 50 groups.
#
#   * backbone and dense exit unchanged from the TN run a7baae2: TN (clip-JEPA-fine-tune dd067b2b) epoch 6, qq mode,
#     placement A (EXIT_BLOCK 8, EXIT_TAU 0.07), configs/eva_vitl_336_tn_hit_grouping_fixedmix.yaml (_BASE_ = the TN config).
#   * new: before the head's first layer, the cost volume (cosine of every 24 x 24 cell with every class) is mixed with
#     group scores: learned q/k projections of CLIP's dense features + block-8 tokens (detached, no gradient into CLIP)
#     give an affinity; average linkage merges cells while their mean affinity is >= 0.5 (adaptive group count); HiT's
#     soft weights pool and read back group scores; a learned per-cell gate (0.5 at the start) mixes them with the cell's
#     own scores. Grouping loss (weight 0.4): balanced BCE "same true class" on the affinity, from the training labels.
#   * run 2 changes (vs run 91d55e3, ADE150 40.71 model_best / 40.79 final): GROUP_MIX 0.5 = fixed half own + half group
#     score for every cell, no learned gate (run 1's gate closed: mean 0.22, 46 % of cells near 0; perfect groups then
#     gave only +0.18, eval 16), and GROUP_COUNT 50 = every input cut to exactly 50 groups instead of threshold 0.5
#     (run 1: ~6-7 coarse groups per input). Grouping inputs, affinity, loss and recipe unchanged.
#   * motivation: evals 08-09 (MyRuns-OVSS/evals): perfect groups before the head would give ADE150 43.1 vs 40.61;
#     untrained borrowed groups 40.78. This run tests whether learned groups close that gap.
#   * differs from a7baae2 (TN e6 + A, 40.61 ADE150 bf16) only in the grouping. Recipe identical: COCO-Stuff, bf16 AMP,
#     IMS_PER_BATCH 1 x GRAD_ACCUM_STEPS 4, BASE_LR 2e-4, CLIP q/v lr x0.01, MAX_ITER 80000, COCO-Stuff eval every 5000.
#   * final benchmarks: bash scripts/exp_final_eval.sh configs/eva_vitl_336_tn_hit_grouping_fixedmix.yaml (the same config).
#   * output: MyRuns-OVSS/<branch>/<commit8>_<slug>/ (set by run_experiment.py); relaunching resumes from the last
#     periodic checkpoint there. Override any config value by appending KEY VALUE pairs to this script's arguments.
#
# Run from the DeCLIP_CATSeg conda env:  conda activate DeCLIP_CATSeg && bash scripts/exp_catseg_tn_hit_grouping_fixedmix.sh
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
--config-file configs/eva_vitl_336_tn_hit_grouping_fixedmix.yaml \
--num-gpus 1 \
--dist-url auto \
TEST.AMP_DTYPE bf16 \
"$@"