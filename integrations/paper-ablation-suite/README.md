# Independent Exp1 / Exp2 paper experiments

All implementation in this directory is new. Existing outputs, frozen legacy source modules and `v9-cegar-e2e-v1` are not rewritten. The `clean_ab.py` / `run_clean_ab.sh` here are **new multi-scene compatibility entries**, not edits to the hash-pinned original entries under `exp1-joint-supervision/`.

## GPU commands: two independent terminals

Run from the repository root; set these variables in each terminal:

```bash
export HUGSIM_EXTERNAL_ROOT=/inspire/hdd/global_user/guoluosong-253108120129
D="$PWD/integrations/paper-ablation-suite"
```

Task A, physical GPU 1:

```bash
CUDA_VISIBLE_DEVICES=1 bash "$D/run_task_a.sh" all \
  --output "$PWD/outputs/paper_ablation_suite/exp2_no_roi_ready"
```

Task B, physical GPU 2; discover the entire external root, not just the eight primary examples:

```bash
CUDA_VISIBLE_DEVICES=2 bash "$D/run_task_b.sh" all \
  --external-root "$HUGSIM_EXTERNAL_ROOT" \
  --output "$PWD/outputs/paper_ablation_suite/exp1_multiscene_ready"
```

Optional: distribute Task B across GPUs 2 and 3, one process per GPU (do not assign GPU 1 while Task A uses it):

```bash
bash "$D/run_task_b.sh" all --gpu-list 2,3 \
  --external-root "$HUGSIM_EXTERNAL_ROOT" \
  --output "$PWD/outputs/paper_ablation_suite/exp1_multiscene_ready"
```

The selected GPU alone is checked with nvidia-smi. A shared legacy service lock allows these two new workflows to coexist, while a UUID-specific exclusive lock prevents two new jobs using the same GPU. A legacy exclusive service lock or STOP causes refusal, not bypass. Locks do not rewrite the old lock contents or any v9 directory. JIT/Hugging Face caches are scoped to the new suite output tree.

## Task A: TranslationSwap no-ROI ablation and LPIPS/FID-36

Source: `phase26/novel_swap_distillation_v1/scene551_ego_native3`. All 36 edited held-out IDs are fixed to the existing evaluation. New steps:

1. `prepare`: hash-check source images/teacher files, bind original checkpoint/program/lighting, verify local LPIPS and Inception weights. No network, random-weight or identity-image fallback.
2. `metrics-existing`: compute LPIPS-Alex and FID-36 for existing w/o-repair/Ours images. Recompute classical masked metrics from saved uint8 images as well; cache original CNN features for the final table.
3. `teacher`: separate existing teacher-environment subprocess generates new targets using the **unneutralized original-pose reference**. Same prompt, seed, one inference step, timestep 199 and frozen DiFix weights as before. Original-pose replay remains recorded RGB.
4. `train`: new renderer/optimizer, original parent checkpoint, identical structure policy/seed/interleaved sample order, 51 novel + 51 original training views × 12 epochs = 1,224 updates. Keep stale-region/dynamic **loss-mask policy** unchanged: only reference neutralization is disabled. Reject changed accepted row sets/budgets. Before optimization, independently verify the current renderer against all archived baseline views (mean RGB difference <=0.5%). Only approved background/road color tensors may change; native checkpoint invariants verify geometry/actors stayed frozen.
5. `rerender`: native reload of the new candidate with exact external swap program and light/image-ID conditioning, then 36 actual new GPU renders. No copying old RGB as candidate output.
6. `metrics`: compare all three render branches to the **same existing Ours DiFix pseudo-GT and saved static-valid masks**. Do not compare each branch to its own generated teacher. Existing LPIPS/FID features are reused. Produce CSV/JSON/Markdown and new full-view/zoom comparison PNG/PDF.

Evaluation conventions:

- PSNR, L1, Edge L1 and SSIM-derived errors use the common saved static-valid mask.
- Historical `quality_policy.loss_terms()['ssim']` is **(1−SSIM)/2**. The new table explicitly reports `one_minus_ssim=2*legacy_ssim_loss`; it does not silently relabel the old half-scaled loss. Original reports are untouched.
- Recomputed classical metrics use exported uint8 RGB consistently; small rounding differences from historical float-render scores are expected.
- LPIPS and FID use **full RGB**, without masking/zero-padding. LPIPS loads every Alex parameter and normalization buffer strictly from the existing metric-only package.
- FID uses torch-fidelity's TF-compatible Inception pool3 2048 features. The rank-deficient 36-sample empirical Gaussian distance is computed with an exact low-rank SVD formula, not PCA truncation or fabricated regularization. It is **FID-36**, strongly sample-biased, not a population-quality estimate.
- The common reference is **Ours-generated pseudo-GT**, which can favor that teacher and is not measured novel-view truth. This experiment isolates reference conditioning, not teacher hallucination or physical geometry recovery. No improvement is assumed and no candidate is promoted automatically.
- Teacher assets, neutral SMPL NPZ construction, source frame/camera IDs, external swap program and frozen light fingerprint remain explicit. New renderer code is pinned independently; no historical admission hash is overwritten or monkey-patched to pass.

Artifacts in the new Task A directory:

```
plan.json, rows.json, preflight.json
metrics_existing.{json,csv}, metrics_existing_features.npz
no_roi/pseudo_gt/manifest.json + newly generated target images
no_roi/train/checkpoint_distilled.pth, receipt.json, steps.jsonl
no_roi/evaluation/*_after.png, receipt.json
metrics_all.{json,csv}, metrics_all_features.npz
exp2_updated.png, exp2_updated.pdf, REPORT.md
```

Local Inception weights were found and strictly loaded during CPU preflight. Override with `--fid-weights /path/to/torch-fidelity-compatible.pth` at prepare or `FID_WEIGHTS`. Missing weights stop with a concrete path/error; the scripts do not download them.

Run only existing-image metrics, or any stage, independently:

```bash
CUDA_VISIBLE_DEVICES=1 bash "$D/run_task_a.sh" metrics-existing --output "$PWD/outputs/paper_ablation_suite/exp2_no_roi_ready"
```

## Task B: every compatible available sequence

- Scan `$HUGSIM_EXTERNAL_ROOT` for numeric scene roots containing sibling images/LiDAR folders. Discover all compatible copies, not a hardcoded scene whitelist. Non-Waymo layouts, missing calibrated camera 0/1/2, noncontiguous poses, unsupported LiDAR schemas and missing required files are rejected with reasons. Waymo Nx14 is required; arbitrary nuScenes/Qcraft point clouds are not silently interpreted with Waymo axes.
- Initial discovery checks all required file names, calibration and sampled file contents; advisory per-directory metadata caches and progress make repeated scans resumable. **Each selected worker performs a full deep content check before any GPU work**. Directory timestamps invalidate the advisory cache; worker deep validation remains authoritative.
- Same trajectory/calibration fingerprints are counted once. Different sequences that reuse a numeric ID receive independent `ID-signature` output keys. Both canonical raw data paths and duplicate reasons are retained in `scan.json`. The primary adscenegraph dataset is preferred when equivalent copies exist.
- Preserve the v4 30,000-point random/static-SH architecture, initialization/optimizer seeds, generic AABB margins, 5 trainable Gaussian fields, learning rates, RGB objective and 0.01 native DepthLoss. No old scene-trained weights enter initialization. Shared metric-only CNN weights are evaluation-only.
- Explicit `--scene ID` and optional `--data DIR`; data paths are aliased inside the new output directory, not edited externally. Camera IDs 0/1/2, source frame 0 excluded, every tenth source frame held out. Adapt only source sequence length and normalization clock. Source 551's initial XYZ/colors and 300 sample order were checked **exactly equal to v4**.
- Each arm always performs 300 updates from the common untrained checkpoint with a fresh optimizer. With fewer than 100 eligible times, repeat the same shuffled sequence to keep 300 updates and record that repetition. A's LiDAR constructor is blocked during training; B explicitly invokes the native real-LiDAR depth adapter. Observation point clouds and decision models are disabled.
- Separately reload/render all native held-out views for A/B and compute PSNR/SSIM/LPIPS plus real-LiDAR depth MAE/RMSE/p95. The static SH control remains undertrained; this is not full multi-node PBR convergence or a complete HUGSIM quality claim.

Single-scene compatibility command:

```bash
CUDA_VISIBLE_DEVICES=2 bash "$D/run_clean_ab.sh" all --scene 551 \
  --output "$PWD/outputs/paper_ablation_suite/scene551_independent"
```

The batch runner records each worker command/log/exit code, continues other sequences after a failed worker, and only aggregates **complete paired A/B results**. Aggregation gives one vote per scene-sequence, with **sample standard deviation (ddof=1)** and paired B−A differences; std is undefined/null for fewer than two sequences, never a fake zero. Reports explicitly list missing/failed sequences and incomplete coverage.

Artifacts: `scan.json`, `commands.json`, `execution.json`, `scenes/<ID-or-key>/`, `aggregate.json`, `aggregate.csv`, `REPORT.md`. A scene contains original seed/config/protocol, common checkpoint, independent `short/{A,B}/` checkpoints and independent `evaluation/{A,B}/` renders/receipts. Compatible completed arms are reused; incomplete directories are retained and not overwritten.

## CPU checks / dry runs

```bash
bash "$D/run_task_a.sh" prepare --output "$PWD/outputs/paper_ablation_suite/exp2_no_roi_ready"
bash "$D/run_task_a.sh" all --dry-run --output "$PWD/outputs/paper_ablation_suite/exp2_no_roi_ready"

bash "$D/run_task_b.sh" all --dry-run --external-root "$HUGSIM_EXTERNAL_ROOT" \
  --output "$PWD/outputs/paper_ablation_suite/exp1_global_index_only"

bash "$D/run_clean_ab.sh" prepare --scene 3 \
  --output "$PWD/outputs/paper_ablation_suite/scene003_cpu_check"

source "$D/env.sh"
"$PY" -B -m unittest discover -s "$D" -p test_suite.py
```

This session: Python AST and shell syntax passed; 4 regression tests passed (low-rank FID equivalence/identity, malformed-scene rejection, per-GPU locking, protected paths). Actual local Inception CPU forward produced finite 2048-D features, LPIPS strict load passed, all 55 teacher assets verified and the three actual DiFix component classes imported in the teacher environment. Primary eight scenes (3/23/31/172/233/551/552/621) passed discovery and produced eight dry-run commands; scene3 (198 frames) and scene551 (199 frames) passed full CPU preparation. A full-root traversal discovered 2,180 candidate directories; full-root content screening was not completed in this session, so no final full-corpus usable count is claimed. It runs and caches progressively when the full-root batch command is launched. **No GPU teacher inference, training or new evaluation results were generated in this preparation session.**

Prepared CPU artifacts: `outputs/paper_ablation_suite/exp2_no_roi_ready/preflight.json`, `exp1_cpu_dryrun_ready/{scan,commands}.json`, `exp1_scene003_probe/preflight.json`, `exp1_scene551_probe/preflight.json`. Do not reuse the eight-scene dry-run directory for the full-root cohort: changing the scan root is explicitly rejected. Use the distinct full-root output in the GPU command above.

## Resume Task A after the SMPL converter pin migration repair

The ready plan originally paired the migrated `integrations/chain-repair/` converter path with the archived `outputs/` converter SHA256. The migrated script adds portable path handling; all function/class bodies, including the actual `unpack_from_npz` reader, are identical. The converter is a real runtime dependency, so its verification remains enabled. New preparation now pins the file actually executed, while retaining the historical NPZ/provenance checks.

For the existing `exp2_no_roi_ready` run, the plan/code-pin update and CPU SMPL check are recorded under `recovery/smpl_converter_*/repair_receipt.json`, together with the original plan and a SHA256 inventory proving preservation of all 174 teacher rows and their target/mask files. The empty directory left by failed training was moved into the same recovery folder. Earlier development plans (`v1/v2/v3`) and source experiment contracts remain unchanged. Existing metric files are preserved; changing the plan digest makes their cache stale, so final metrics may recompute them.

Continue from training; do not run `prepare` or regenerate the teacher in this existing directory:

```bash
R="$PWD/outputs/paper_ablation_suite/exp2_no_roi_ready"
CUDA_VISIBLE_DEVICES=1 bash "$D/run_task_a.sh" train --output "$R" &&
CUDA_VISIBLE_DEVICES=1 bash "$D/run_task_a.sh" rerender --output "$R" &&
CUDA_VISIBLE_DEVICES=1 bash "$D/run_task_a.sh" metrics --output "$R"
```

Use the repository-root working directory and the `HUGSIM_EXTERNAL_ROOT` / `D` setup shown above. These commands reuse the completed teacher manifest and start the student at update 1; the failed attempt had produced no training steps or checkpoint. Do not move a nonempty failed training directory without first checking for recoverable steps/checkpoints.

### Conditioning context repair

The historical regeneration entry is `dispatch() -> configure()`, where `configure()` sets module-level `CONTEXT` from the verified job. `prepare()` only records that context. The TranslationSwap wrapper likewise calls the regeneration module's `configure()` before making its renderer. Task A replaces the constructor for independent outputs, so assigning only `self.conditioning` omitted the module context still read by inherited `frame()`.

Task A now loads a private regeneration module per renderer, checks its policy file/hash and accepted validation report using native `validate_policy()`, verifies the policy checkpoint matches the experiment parent, and binds a deep copy of `job.conditioning` before creating the renderer. This covers both train and rerender. It also retains native split, lighting fingerprint and training-clock checks. It does not invoke historical dispatch, overwrite `framework.Renderer`/`quality.Renderer`, or alter the historical workflow. A temporary import binding prevents unrelated native modules named `experiment` from supplying the wrong quality implementation.

CPU regression tests cover inherited `frame()`/`rgb()`, correct image ID, policy SHA audit, held-out lighting interpolation, a nonzero color gradient, hook cleanup, per-renderer context separation, unchanged global bindings, and rejection of changed policy/wrong parent. Native rasterization/training still requires the GPU command above. Existing ready-run repair evidence and the before-plan backup are under `recovery/conditioning_context_*/`; teacher data are unchanged. Resume with the same **train -> rerender -> metrics** commands above, without prepare/teacher regeneration.
