#!/usr/bin/env bash
# Tracked 80k run, fresh TN e6 initialization.
# The trained crop ranker only runs after model_final.pth is saved.
set -eo pipefail
cd "$(dirname "$0")/.."
[ ! -f exp/env.sh ] || source exp/env.sh
set -u
export EXP_LAUNCH_SCRIPT="scripts/exp_tn_curriculum_vocab.sh"
export PYTHONPATH="$PWD/cat_seg/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
export OPENCV_FOR_THREADS_NUM=1
config=configs/eva_vitl_336_tn_dinov3_curriculum_vocab.yaml
clip=${RERANK_CLIP:-/home/viktor/MasterDisertatie/Code/clip-JEPA-fine-tune/checkpoints/EVA02_CLIP_L_336_psz14_s6B.pt}
test -s "$clip"
run=$(python -m exp.where)
mkdir -p "$run"
weights="$run/model_final.pth"
if [[ ! -s "$weights" ]]; then
    python -u run_experiment.py --config-file "$config" --num-gpus 1 --dist-url auto
fi
test -s "$weights"
echo "Final checkpoint: $weights. Starting paired base and crop-supported evaluations."
bash scripts/exp_final_eval.sh "$config" "$weights" TEST.CROP_RERANK_CLIP "$clip"
