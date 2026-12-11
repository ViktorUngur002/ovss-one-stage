# OVSS stage — decisions, open parameters, known issues

Living record. Update it when the user settles something (date it), so later sessions don't re-open
closed questions or silently assume an undecided value.

## Decided

- **2026-11-20** Repo = the authors' `DeCLIP_CATSeg` branch (`bb2990c`) as one commit, plus the
  single-GPU fixes already made on the PC (torch.load `weights_only=False`, `xattn: false`,
  `IMS_PER_BATCH 1`, dataset/checkpoint paths, trimmed requirements). Upstream git history not kept.
  Branch `Initial_run_DeCLIP_CATSeg_results_reproduction`.
- **2026-11-20** First goal: reproduce the authors' CAT-Seg + DeCLIP EVA-L/14-336 result with their
  released backbone (`DeCLIP_EVA-L_DINOv2-L_csa_0.05_2.0.pt`, csa mode). Stage-1 code (qq mode,
  SDPA, placements A/B) is **not** ported yet.
- **2026-11-20** Evaluation as upstream: in-training eval on `DATASETS.TEST` (COCO-Stuff val) every
  `TEST.EVAL_PERIOD` (5000); the six benchmarks (ADE847, PC459, ADE150, PC59, VOC20, VOC21) only after
  training (`scripts/exp_final_eval.sh`, `model_final.pth` as upstream `eval.sh`). Best checkpoint =
  in-training COCO-Stuff mIoU.
- **2026-11-20** Tracking as in clip-JEPA-fine-tune: branch = wandb group, commit = run; wandb
  project `OVSS One stage arch experiments`; runs in `/mnt/win-data/MasterDisertatie/MyRuns-OVSS/`; keep the newest
  periodic checkpoint + `model_best.pth` + `model_final.pth`; fp16 best weights to `gdrive:MyRuns-OVSS`.
- **2026-11-20** Environment: the existing conda env `DeCLIP_CATSeg`; launch scripts put this repo's
  `cat_seg/src` first on `PYTHONPATH` (the env's editable `open_clip` still points at
  `/home/viktor/MasterDisertatie/DeCLIP-CATSeg`).
- **2026-11-20** `SOLVER.BASE_LR` **1e-4** (configs/eva_vitl_336.yaml) for batch 1: the paper's 2e-4 at
  batch 4 scaled by sqrt(1/4), the square-root rule for Adam/AdamW (Malladi et al. 2022). Rejected:
  keeping 2e-4 (full-model clip norm 0.01 already fixes the step size, but each step is 4x noisier in
  direction) and linear scaling to 5e-5 (stage 1's rule, derived for SGD, likely too conservative for
  AdamW at a fixed 80k iterations). CLIP q/v lr follows at x0.01 = 1e-6.

- **2026-11-22** Run 3cb3861 (batch 1, lr 1e-4) finished: best = iteration 70000 (COCO-Stuff val 47.38);
  fp16 sliding-window eval (`MyRuns-OVSS/evals/01_*`): ADE150 38.75, PC59 61.57 vs the authors' 40.59 / 63.79.
  Next run (user's choice): `IMS_PER_BATCH` **2**, `BASE_LR` back to the paper's **2e-4** (unscaled; the sqrt
  rule would give 1.41e-4). Two changes at once: twice the images seen at 80k iterations and a higher lr, so
  the run cannot separate them. Batch 1 trained at 16.5 GB peak, so batch 2 may not fit in 20 GB.
  Eval-only `TEST.AMP_DTYPE` ("" = fp32, "fp16", "bf16") added; training unaffected.

- **2026-11-22** Batch-2 run f4a1d28 OOM'd at iteration 0 (19.1 GB). fp32 eval of 3cb3861 model_best = 38.75 ADE150,
  identical to fp16 (38.75): fp16 eval is safe. Eval 02 (`MyRuns-OVSS/evals/02_*`, fp32): the **authors' released
  CAT-Seg checkpoint gives 40.59 ADE150 on this machine** (= their README) and our model_final 38.80, so eval, data,
  ROCm and code are cleared; the gap comes from training (3cb3861 saw 80k images vs the paper's 320k, at half the lr).
- **2026-11-22** AMP memory test (100 iters, `MyRuns-OVSS/scratch/amp_memtest`): AMP batch 1 = 14.2 GB, 0.541 s/iter
  (fp32 1.636 s); AMP batch 2 and 4 OOM at iteration 0 in the CAT-Seg head (swin MLP, per-class activations).
  Next run (user's choice): the paper's batch 4 exactly as **IMS_PER_BATCH 1 x SOLVER.GRAD_ACCUM_STEPS 4** under
  **fp16 AMP** (`SOLVER.AMP.ENABLED`), `BASE_LR` 2e-4, MAX_ITER 80000 optimizer steps (320k images), ~48 h training.
  In-training evals under fp16 (`TEST.AMP_DTYPE` now applies to them too, set in the launch script); final
  benchmarks stay fp32 by default. Only difference from the authors' recipe: fp16 numerics. SDPA in the EVA
  backbone / swin window attention kept in reserve (might fit real batch 2, cannot fit batch 4).
- **2026-11-23** Run aaf6fb0 (fp16 AMP, 1 x 4 accumulated): in-training COCO-Stuff val 45.72 @5k, 47.22 @10k
  (3cb3861: 42.93 / 44.24), then **NaN loss at step 13331**: fp16 overflow in the CAT-Seg decoder (fp32 forward of
  model_0009999 on 300 crops: `decoder1.conv.double_conv.0` max |out| 18,325, fp16 max 65504; everything else < 1,700;
  DeCLIP's unscaled last-block q.q^T max 476, not the cause). Fix (user's choice): **bf16 AMP**
  (`SOLVER.AMP.PRECISION bfloat16`, new key, default float16) and bf16 in-training evals; **resume from aaf6fb0's
  model_0009999.pth** in the new run (steps 0-10k fp16, 10k-80k bf16). bf16 = 2.455 s/step (fp16 2.10 s), 14.2 GB.
- **2026-11-24** Reproduction run d594d7e stopped at 55k by the user (resumable from `model_0054999.pth`). Its
  `model_best` (50k, COCO-Stuff 49.18) gives **40.04 ADE150** in bf16 sliding-window eval (`MyRuns-OVSS/evals/03_*`),
  authors 40.59. Accepted as close enough to move on; a TN run trained the full 80k is not step-matched to it.
- **2026-11-24** Branch `TN_placementA_CATSeg_full_run`: CAT-Seg on stage-1 TN (dd067b2b) **epoch 6** (user's choice:
  highest COCO maskpool, 63.4 with placement A; note its training-free ADE20K mIoU is 16.75 vs epoch 1's 18.64),
  read with **placement A, block 8, tau 0.07**, qq mode. New keys `MODEL.SEM_SEG_HEAD.DENSE_MODE / EXIT_BLOCK /
  EXIT_TAU` (defaults = upstream csa); config `configs/eva_vitl_336_tn_placementA.yaml` (use it for the final eval
  too); weights `checkpoints/TN_dd067b2b_epoch6.pt` (state_dict of epoch_6.pt). No padding mask (CAT-Seg never pads
  the CLIP input). Verified on the PC against stage-1 code: max |diff| 2e-6. Under placement A the last block's
  `q_proj` gets no gradient. Recipe otherwise identical to d594d7e (bf16, 1 x 4, lr 2e-4, 80k).
- **2026-11-27** TN run a7baae2 finished: best = iteration 75000 (COCO-Stuff val 49.67; final 49.63). bf16
  sliding-window eval of model_best (`MyRuns-OVSS/evals/04_*`): **ADE150 40.61** = the authors' 40.59. User: fine as is,
  no fp32 re-eval.
- **2026-11-27** Same branch, next run: CAT-Seg on stage-1 **TW** (9c652ffa) **epoch 1** (user's choice: best ADE20K mIoU
  under A+B, 21.21; epoch 6 has the best maskpool, 61.35 A, but A+B mIoU 19.61), **placement A+B in training and eval**
  (user's choice, recommended: the head trains on the features it is evaluated on): A = exit block 8, tau 0.07; B = new
  keys `POST_BLOCK 8`, `POST_TAU 0.1`. B's kernel gets no gradient but its averaging does (stage 1 ran B eval-only under
  no_grad). Config `configs/eva_vitl_336_tw_placementAB.yaml`, weights `checkpoints/TW_9c652ffa_epoch1.pt`. Verified on
  the PC against stage-1 code: A 3e-6, A+B 6e-7 max |diff|. Recipe identical to a7baae2.
- **2026-11-29** TW run 8a16da5 finished: best = iteration 65000 (COCO-Stuff val 49.45; final 49.40). bf16
  sliding-window eval of model_best with the A+B config (`MyRuns-OVSS/evals/05_*`): **ADE150 40.79** (TN 40.61,
  authors 40.59).
- **2026-12-01** Evals 06-09 (`MyRuns-OVSS/evals/06_*`-`09_*`, TN run a7baae2, ADE150): 88 % of final errors already wrong
  in the cost volume, the head's own harm 2.6 % of pixels (class steps, small objects); guidance 4-5x above chance, window
  cut irrelevant; perfect Swin attention +0.6; perfect groups as a vote on the scores +2.5 (head's input, 43.12) to +3.0
  (head skipped, 43.64) on the 24 x 24 grid, +7.8 at pixel level; untrained borrowed groups (CLIP dense cosine) <= +0.17.
- **2026-12-01** Branch `TN_HiT_grouping_CATSeg`: TN e6 + placement A (as a7baae2) plus a **HiT-style learned grouping of
  the cost volume before the head** (`HiTGrouping` in `model.py`, arXiv 2611.22962). User's choices: input = CLIP dense +
  block-8 tokens (`GROUP_FEATURES dense_b8`, detached: no gradient into CLIP), learned q/k (`GROUP_PROJ_DIM 256`), average
  linkage merging while affinity >= `GROUP_THRESHOLD 0.5` (no compression loss: the grouping loss defines merges), HiT soft
  weights `GROUP_TR 0.05`, learned per-cell gate (starts at 0.5), grouping loss = balanced BCE "same true class" on the
  affinity (`GROUP_LOSS_TB 0.1`), **`GROUP_LOSS_WEIGHT 0.4`** (user's choice: grouping grad norm 19.8 vs head 7.9 at the
  start; 0.4 equalises their share of the full-model clip at 0.01). Head stays on at inference; head-off is the second run.
  Checked on the PC (scratch copy): 13.1 GB peak, 0.62 s per micro-step (= a7baae2), grouping loss reaches only q/k.
  Config `configs/eva_vitl_336_tn_hit_grouping.yaml`, launch `scripts/exp_catseg_tn_hit_grouping.sh`. Recipe = a7baae2.
- **2026-12-05** HiT run 91d55e3 finished (`MyRuns-OVSS/evals/10_*`-`16_*`): ADE150 bf16 **40.71** model_best (70k) /
  **40.79** model_final (TN 40.61, TW 40.79); in-training COCO-Stuff best 50.22 (TN 49.67). The learned affinity is good
  (ADE AUC 0.94 vs CLIP cosine 0.86, purer at every group count; no MLP/contrastive variant beat it offline, eval 14), but
  the threshold-0.5 cut gave ~6-7 coarse groups per input (88.8 % pure on ADE, ~71 % on COCO-Stuff) and the learned gate
  closed during training (0.50 -> 0.26 by 10k, 0.22 at 80k, 46 % of cells < 0.2). Test-time cuts cannot recover it:
  threshold 0.6 -> 40.69, oracle groups -> 40.89 (eval 16; eval 09's fixed half/half mix: oracle +2.5).
- **2026-12-05** Same branch, run 2 (user's choice): as 91d55e3 but **`GROUP_MIX 0.5`** (fixed half own + half group score,
  no gate; a learnable gate, delayed or floored, would judge the groups on COCO-Stuff where they are weakest) and
  **`GROUP_COUNT 50`** (every input cut to exactly 50 groups; ADE inputs have ~53 true regions; stable while the affinity
  drifts, unlike a fixed threshold). New keys default to run-1 behaviour (mix -1 = gate, count 0 = threshold); run 1's
  config gives identical predictions with the new code. Checked on the PC: 0.81 s per micro-step (= run 1), 14.7 GB.
  Config `configs/eva_vitl_336_tn_hit_grouping_fixedmix.yaml`, launch `scripts/exp_catseg_tn_hit_grouping_fixedmix.sh`.
- **2026-12-08** HiT run 2 ce138b2 finished: model_best (75k, COCO-Stuff 50.17) ADE150 bf16 **40.65** (seen 50.05 / unseen
  34.72; TN 40.61). The grouping line is closed: training-free DINOv3 pixel groups (eval 23) +0.10, learned DINOv3 / V-JEPA 2.1
  "gluer" (eval 25) <= +0.02; perfect groups need exact borders (oracle on the 8 px grid 44.90 vs pixel 48.36, eval 24).
- **2026-12-10** Eval 37: 89.6 % of TN's final ADE150 errors are also wrong in the authors' DeCLIP CAT-Seg (two DeCLIP runs:
  92.6 %); DeCLIP's final errors are 89.1 % already in its cost volume (TN 88.4 %). The leftover errors are shared (EVA-CLIP +
  CAT-Seg recipe, mostly unseen classes), not caused by stage 1. Short runs (5k, scratch code, `scratch/short_runs`):
  softmax CE 46.29, aux cost loss 45.51, 1 head layer 46.43, SAM guidance 46.37, TN e1 A 45.88 / A+B 46.28 vs TN 46.31.
- **2026-12-11** Branch `TN_DINOv3_guidance_CATSeg` (from ce138b2, grouping off): TN e6 + placement A as a7baae2 plus **frozen
  DINOv3 ViT-L/16 (LVD-1689M) guidance**: each CLIP input view at 768 x 768 -> 48 x 48 x 1024 patch tokens, added through
  zero-initialised 1x1 convs to the appearance guidance (pooled to 24 x 24) and the decoder's two guidance maps. New keys
  `DINO_GUIDANCE` (weights path, "" = off) and `DINO_CODE_DIR`; DINOv3 not trained, not in the checkpoints. Exactly the
  short run "dinoguid": COCO-Stuff 46.79 @5k / 48.26 @10k (TN 46.31 / 47.29, HiT run 1 46.32 / 47.62), ADE150 37.60 @5k /
  38.31 @10k (TN 36.71 @5k). Full run with the a7baae2 recipe (user's choice); 2.86 s/step, 15.3 GB, ~70 h. Config
  `configs/eva_vitl_336_tn_dinov3_guidance.yaml`, launch `scripts/exp_catseg_tn_dinov3_guidance.sh`.
- **Known upstream quirk (not fixed):** `CATSegPredictor.get_text_embeds` caches the text embeddings at the first
  eval and reuses them in every later in-training eval although the text encoder keeps training, so in-training
  COCO-Stuff numbers after the first eval (and the model_best pick) use stale text features. Final benchmarks
  (fresh model) are unaffected.

## Undecided (do not assume a value; propose one with reasoning when we get there)

| Parameter | Upstream (paper, 4 GPUs) | Here now | Notes |
|---|---|---|---|
| Batch | 4 | 1 x 4 accumulated (bf16 AMP) | decided 2026-11-22; batch 2+ does not fit even with AMP |
| MAX_ITER | 80000 | 80000 | optimizer steps; with accumulation = the paper's 320k images |
| CLIP_MULTIPLIER | 0.01 | 0.01 | CLIP q/v LR = 2e-6 with BASE_LR 2e-4 |
| EVAL_PERIOD | 5000 | 5000 | 16 COCO-Stuff evals; fp16 14.5 min each (fp32 28.5 min); bf16 from 2026-11-23 |
| Final-eval weights | model_final | model_final | model_best is the alternative |
| Our backbones in CAT-Seg | — | TN e6 + A (40.61 ADE150); TW e1 + A+B (40.79); TN e6 + A + HiT grouping (40.71 / 40.79); run 2 fixed mix + 50 groups (40.65); TN e6 + A + DINOv3 guidance (running) | TN without placement A (EXIT_BLOCK 0) ablation not decided |
