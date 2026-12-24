# TN + DINOv3 with curriculum and variable vocabulary

Run from the repository root in the DeCLIP_CATSeg environment, after configuring exp/env.sh as described in [experiment tracking](README.md).

```bash
bash scripts/exp_tn_curriculum_vocab.sh
```

The launcher starts a tracked 80,000-step run from TN epoch 6, with seed 12753110. This is the seed of the original 8960cac run's first 5,000 steps (same initial head and crops) and of the 5k screens. The original was resumed at 5k and 10k with new seeds (17981204, 47355771), so later crops differ. It resumes from the last periodic checkpoint for this commit. If model_final.pth already exists, it proceeds directly to evaluation. Use a new commit for a different experiment.

**Training.** Keep placement A (block 8, temperature 0.07) and frozen DINOv3 guidance. For each COCO-Stuff crop, retain all present classes and sample the remaining names to reach 64, 96, 128 or 171. Weight sampled absent classes by inverse inclusion probability. Compute per-pixel weights from eight-connected components before remapping class IDs. Apply the mean-normalized inverse square root of region area through step 1,000, fade linearly to uniform at step 4,000 and keep uniform through step 80,000. The class sampler remains active throughout. Void targets remain all-negative with spatial weight one. The sampler has its own checkpointed RNG. DINOv3 stays frozen. The text cache is invalidated on return to training.

**Evaluation.** COCO validation every 5,000 steps uses all 171 names and no reranker. The final six benchmarks use model_final.pth, five views, pooling [1,1] and bf16. Each image is segmented once. The two evaluators save base predictions in inference/ and refined predictions in reranked/ under each benchmark. W&B records final_mIoU/<dataset> and final_mIoU/<dataset>_crop. The reference shell script accepts RERANK_CLIP to override the local path to EVA02_CLIP_L_336_psz14_s6B.pt.

**Frozen classifier.** crop_rank.json stores the 15 feature means and scales, 15 regression coefficients and bias from the COCO-trained reader (rank.pt SHA-256 8542d9341bdedb4310df6014f2788955e86394161f6558fac044a01dd1df5c64). It was fitted on 1,557 eligible regions from 512 COCO train images using the 5k curriculum-only segmenter. The crop-supported rule uses a 0.1 adjusted log-odds threshold, a runner-up score at least half the winner's and a positive original EVA crop margin. All parameters stay fixed. Class IDs remain full-width on the large vocabularies. VOC21 uses the existing background mapping after the swap.

**Sanity checks.** Run the tests before launching.

```bash
PYTHONPATH=cat_seg/src:. python -m unittest discover -s tests
```
