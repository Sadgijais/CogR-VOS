# CogR-VOS

**Cognitive Memory and Event-Driven Reasoning for Zero-Shot Referring Video Object Segmentation**

A training-free system that keeps track of *who the target is* across a video, notices when tracking stops being trustworthy, and calls an expensive reasoning model only at those moments.

> **Direction (since early Nov 2026):** this repository is now reported as an **empirical analysis of failure propagation** in training-free R-VOS, not as a claim of a new winning method. See "Direction and takeaways" below. Every number is on a selected subset from a single run.
>
> Status: V0 baseline complete (J&F 50.48). V1 (Semantic-Temporal Target Memory) complete (J&F 50.97, a no-regression result). V2 (Tracklet Coherence Score) complete (passive 50.97, gated 50.40 is a negative result). V3 (event-driven VLM) built and run once with a real VLM (J&F 50.58): no accuracy gain on Ref-DAVIS17, about 52x fewer VLM calls than every-frame. V4 (memory-grounded re-identification) is complete and was run on all 30 videos: V4-memory 50.87 and V4-vlm 50.86 J&F, no gain over V2 on Ref-DAVIS17 (it has only 4 vanishing targets); a post-hoc margin gate gave 50.90. See the V4 section below. Task 6 (MeViS and Long-RVOS subsets, candidate-selection arms, failure and cost analysis) is run and analysed; the main finding is that most failures start at frame-0 grounding, and memory, TCS and re-ID gave no J&F gain on those subsets. See the Task 6 section below.

---

## Direction and takeaways

The system below (V0 to V4) was built to test whether identity memory, a trust score, event-driven reasoning and re-identification help a frozen Grounding-DINO + SAM 2 pipeline. On the subsets we ran, they did not give a proven accuracy gain, and the analysis points to where the loss actually is. Three takeaways:

1. **Initial grounding is the dominant failure point.** 127 of 191 visible MeViS sentences (66.5%) are already failing at frame 0, and a wrong start stayed wrong in 118 of 119 cases; on Long-RVOS 21 of 29 fail from the first frame.
2. **The correct target is often among the candidates but hard to select.** Right box in the top-5 pool: 82.7% (MeViS) and 86.2% (Long-RVOS); ranked first: 37.7% and 27.6%. The ground-truth-box start (a diagnostic ceiling, not method performance) gives 64.29 and 61.15 J&F against 26.88 and 30.38. No selection arm recovered more than about 24% of that gap, and no paired interval excludes zero.
3. **Downstream memory, coherence, reasoning and recovery did not repair a wrong initial anchor.** Event-driven VLM use gave an efficiency benefit (76 against 3,923 queries on Ref-DAVIS17) at about the same J&F, not an accuracy gain.

What is **not** claimed: significance, state of the art, that the trust score predicts failure, that the VLM is accurate, validated manual coding, or that no one has done this. Where this repository compares with other work, it says "among the papers we collected" (57 papers, structured reading, not a systematic review). An oracle is a diagnostic ceiling only.

Status of the four original hypotheses on the subsets run (selected subsets, single runs; absence of a proven gain here is not proof of no effect on the full benchmarks):

| ID | Claim | What the subsets showed |
|---|---|---|
| H1 | Memory improves identity preservation | Not supported: V1 minus V0 is -0.95 (MeViS) and -0.44 (Long-RVOS), intervals include zero; Ref-DAVIS17 50.97 against 50.48 (no-regression only; about 90% of that gain from five expressions) |
| H2 | Coherence score identifies unreliable tracking | Not supported: detection AUROC 0.458 (MeViS), 0.552 (Long-RVOS), 0.56 (Ref-DAVIS17), near chance |
| H3 | Event-driven calls cut VLM cost without losing quality | Cost side shown on Ref-DAVIS17 only (76 against 3,923 calls, about 52x fewer). Quality: J&F 50.58 is within 0.10 of the no-VLM V0 (50.48) and 0.39 below V2 (50.97); no accuracy gain. On MeViS and Long-RVOS the VLM ran on one video per dataset (examples, not rates) |
| H4 | Memory-grounded re-ID improves recovery | Not supported: Ref-DAVIS17 V4-memory 50.87 and V4-vlm 50.86 against V2 50.97; Long-RVOS V4-memory is -1.47 against V0, mostly one video (see known limits) |

## Problem

Given a video and a sentence such as *"the boy in the red shirt"*, produce a pixel mask of that target in every frame. The target may be occluded, leave the frame, come back, or stand among look-alike distractors.

Existing tracking and segmentation models propagate masks well but accumulate **identity drift**: the tracker's memory is written from its own predictions, so a slip onto a distractor reinforces itself, and nothing inside the model notices. Running a vision-language model (VLM) on every frame fixes this but is far too expensive. Among the LLM/VLM-based R-VOS systems we read, the ones that reason do so on a fixed schedule chosen before propagation begins (one pivot frame, one key segment), and none of those we read checks whether propagation has since failed.

## Approach

Three frozen models (no training, no fine-tuning) plus control logic between them:

| Component | Role |
|---|---|
| Grounding-DINO | Text to candidate boxes (frame 0, and again during recovery) |
| SAM 2 | Box to mask, and mask propagation through the video |
| VLM (API) | Adjudicates between candidates; never produces pixels |

Four components sit on top of the backbones (the design; whether each helps is what the results sections below test):

1. **Semantic-Temporal Target Memory (STTM):** a bounded store of the target's identity with six fields: semantic, appearance, motion, spatial, context, reliability. Writes are gated on track validity.
2. **Tracklet Coherence Score (TCS):** a cheap per-frame score `c_t = w1*mask_affinity + w2*motion + w3*appearance + w4*semantic`, read from cached embeddings so it needs no VLM call. Bands: HIGH continue, MEDIUM monitor, LOW recover.
3. **Event-driven VLM reasoning:** the VLM fires only on the LOW branch, never on the per-frame path.
4. **Memory-grounded re-identification:** after loss, retrieve strong memory states, propose candidates with Grounding-DINO, let the VLM compare them, resume propagation. If no valid candidate exists, emit an empty mask (target absent).

**As built (V0 to V4, Ref-DAVIS17).** The list above is the design. What is implemented and measured: all six memory fields exist, but only appearance, spatial, reliability and the visible/absent log affect decisions (V1). The coherence score is computed for every frame, but in the shipped V2 it only records; letting it control the memory (gated) was worse. The VLM is called at events (disappear, reappear, coherence drop, suspected drift, distractor confusion), not only on the LOW band. V3 can blank a mask the VLM calls wrong. V4 re-identification finds and restarts the target, but it does not yet emit an empty mask when no valid candidate exists, so it cannot say "the target is absent"; an abstain option is the next step. See the result sections below for what each layer did.

**Training-free claim, stated precisely:** all three backbones are frozen. The remaining hyperparameters (memory size, write thresholds, coherence weights, band thresholds) are set on Ref-DAVIS17 only and then frozen. They are never re-tuned on MeViS, Ref-YouTube-VOS or Long-RVOS.

## Hypotheses

| ID | Claim | Evidence |
|---|---|---|
| H1 | Semantic-temporal memory improves long-term identity preservation | Long-RVOS, MeViS |
| H2 | Explicit coherence estimation identifies unreliable tracking | Long-RVOS, reported as DRE and NRE |
| H3 | Event-driven invocation reduces VLM calls without losing quality | All datasets, VLM calls per frame |
| H4 | Memory-grounded re-ID improves recovery after disappearance | Long-RVOS recovery rate |

## Ablation ladder

| Variant | Memory | Coherence | VLM | Re-ID | Tests |
|---|---|---|---|---|---|
| V0 | - | - | - | - | Zero-shot backbone baseline |
| V1 | yes | - | - | - | H1 |
| V2 | yes | yes | - | - | H2 |
| V3 | yes | yes | event | - | H3 |
| V4 | yes | yes | event | yes | H4 and system value |
| V5 | yes | yes | every frame | yes | Upper bound (quality ceiling, full cost) |
| V6 | yes | yes | once at clip start | yes | Scheduled reasoning (AL-Ref-SAM 2 / VISA style) |

The central experiment is **V4 vs V6 at a matched VLM call budget**. If event-driven reasoning cannot beat one-shot reasoning at the same number of calls, the contribution is the memory, not the trigger.

## Current result: V0 baseline

Grounding-DINO on frame 0, SAM 2 propagation to the end, nothing else. Full Ref-DAVIS17 val split: 30 videos, 61 objects, 480p.

| Metric | Value |
|---|---|
| Mean J | 56.01 |
| Mean F | 44.94 |
| **Mean J&F** | **50.48** |
| Published Grounded-SAM 2 reference | 66.2 |

Failure breakdown (61 expressions):

| Mode | Count | Share |
|---|---|---|
| poor_mask_quality | 30 | 49% |
| grounding_failure | 16 | 26% |
| ok | 10 | 16% |
| track_lost_no_distractor | 3 | 5% |
| identity_drift | 2 | 3% |

**Reading it.** The gap to 66.2 is mostly a mask-quality ceiling: V0 uses `sam2.1-hiera-tiny`, the only variant that fits a 4 GB GPU, and F sits about 11 points below J (right area, rough edges). 50.48 is kept as the working baseline; V0 is deliberately not re-tuned to chase 66.2. Identity drift plus track-lost account for only 5 of 61 expressions, so Ref-DAVIS17 serves as no-regression evidence, and H1-H4 are decided on Long-RVOS.

The exact code that produced this number is tagged `v0-baseline-50.48`.

## Current result: V1 (Semantic-Temporal Target Memory)

V0 plus a bounded identity memory (frame-0 anchor plus up to 3 curated entries) whose stored frames are fed back to SAM 2 as conditioning frames. Same 30 videos, 61 objects and backbones as V0. V1 reuses the V0 pipeline, so its code lives in `baseline_v0/` and its results in `results/v1_sttm/`.

| Metric | V0 | V1 |
|---|---|---|
| Mean J | 56.01 | 56.48 |
| Mean F | 44.94 | 45.46 |
| **Mean J&F** | **50.48** | **50.97** |
| Total inference time | 2126 s | 2794 s (+31%) |
| Peak GPU memory | 721 MB | 805 MB |

Failure-mode counts are identical to V0. This is a no-regression result, not evidence that memory improves segmentation: about 90% of the gain comes from five expressions, and Ref-DAVIS17 has almost no occlusion. H1 is decided on Long-RVOS or MeViS. In V1, only appearance, spatial, reliability and the visible/absent state affect decisions; the semantic, motion and context fields are stored and logged for V2 and V4. See `results/README.md` for details. Code is tagged `v1-sttm-jf50.97`.

## Current result: V2 (Tracklet Coherence Score)

V1 plus a per-frame score `c_t`, a weighted geometric mean of four consistency terms (mask, motion, appearance via DINOv2, semantic via CLIP) with equal, untuned weights. Frozen thresholds tau_low 0.81 and tau_high 0.92 (`baseline_v0/config_v2_final.yaml`, chosen on the 15-video ablation tier by a plan committed before running: `baseline_v0/V2_TUNING_PLAN.md`). Same 30 videos and 61 objects.

| Variant | Mean J | Mean F | Mean J&F |
|---|---|---|---|
| V0 | 56.01 | 44.94 | 50.48 |
| V1 | 56.48 | 45.46 | 50.97 |
| **V2 passive (score logged, memory untouched; ships as V2)** | 56.48 | 45.46 | **50.97** (masks identical to V1) |
| V2 gated (memory written only on HIGH frames) | 55.97 | 44.84 | 50.40 (negative result) |

TCS costs 2.7% of run time and raises peak GPU memory to 1384 MB. Gated V2 failed its pre-registered ship rule (J&F at least 50.47), so passive is V2.

**Honest reading.** The score is a weak failure detector on Ref-DAVIS17: mean IoU is 0.77 on HIGH frames and 0.78 on MEDIUM frames, 44% of alarms are false, and AUROC for degraded frames is 0.56 (the mask term alone scores 0.62, the semantic term 0.45, below chance). Thresholds tuned on the 15-video tier (AUROC 0.746) did not transfer to the full split. Grounding failures (16 of 61 expressions) are invisible to the score. Whether the score works as a trigger is decided on Long-RVOS or MeViS.

## Current result: V3 (event-driven VLM)

The V2 score and its events decide *when* to ask a VLM one small question about crops the tracker already produced ("is this still the same object?", or "is the target visible?" when the mask is empty). Events: disappear, reappear, sudden coherence drop, suspected drift, distractor confusion, with a 10-frame pause between calls. A confident "not the target" answer blanks the mask (abstain). V3 is run as an offline replay of the logged V2 passive run: the VLM never feeds back into SAM 2, memory or the score, so it can blank a wrong mask but cannot recover the target (that is V4). Design and disclosures: `baseline_v0/V3_PLAN.md`.

| Run (V2 passive source = 50.97) | VLM calls | Calls per tracked frame | Mean J&F |
|---|---|---|---|
| **Real VLM (Gemini gemini-3.1-flash-lite), events + abstain** | 76 | 0.019 | **50.58** |
| Ground-truth oracle, events + abstain (ceiling, not a result) | 76 | 0.019 | 48.64 |
| Oracle, periodic schedule, matched budget | 81 | 0.021 | 50.72 |
| Oracle, every frame | 3,923 | 1.000 | 46.29 |

(The oracle uses ground-truth labels, so it is only a ceiling. Its default rule, "not the target when IoU < 0.5", is pessimistic; a post-hoc identity oracle at IoU < 0.10, chosen after seeing results, gives 50.77, 51.08 and 50.58 for events, periodic and every frame.)

The real VLM answered 76 of 76 calls (no errors), took 3.86 s per call, and added about 10% to run time (3,140 s estimated vs 2,846 s). Its "not the same object" warnings were mostly right (8 of 11) but it caught only 8 of the 21 truly lost or absent frames. **No accuracy gain on Ref-DAVIS17**, with the oracle or the real VLM; the cost side works (about 52x fewer calls than every frame). The event trigger found bad frames about as often as random frames, in line with the weak coherence score, and did not beat a fixed schedule at the same call budget. This is a single run of one model on a dataset with almost no drift, so H3 is undecided and must be tested on Long-RVOS or MeViS.

## Current result: V4 (memory-grounded re-identification)

V3 plus a live loop that, when tracking is lost, looks at every candidate object in the frame, picks the one that matches the target, and restarts SAM 2 on it. V3 could only blank a wrong mask; V4 tries to put the right object back. Searches start at a V3 event, and every 10 frames while the mask is empty (10-frame pause after any search). Candidates are the tracker's own mask plus the top-5 Grounding-DINO masks for that frame (duplicates with IoU above 0.7 and masks under 200 pixels dropped), computed once and cached (`baseline_v0/stage_candidates.py`) because the two models cannot share a 4 GB GPU. Each candidate gets a memory score, the geometric mean of appearance (DINOv2 cosine), position and size against the V1 memory, with equal untuned weights; the best 3 form a shortlist. Three choosers: **memory** (take the best if its score is at least 0.6), **VLM** (Gemini picks A, B, C or none, used only at confidence 0.6 or more, at most 5 calls per absent episode and 10 per expression) and an **oracle** (ground truth, a ceiling only; run as a smoke test on two videos, 3 correct restarts). The chosen object is given to SAM 2 as a new prompt at the search frame; earlier frames are never changed and V4 never blanks a mask. All settings were fixed in `baseline_v0/V4_PLAN.md` before any V4 run. Safety check: with the chooser switched off, V4 reproduces the V2 masks exactly (393 of 393 mask files identical on india and kite-surf).

| Run (same 30 videos, 61 objects) | Mean J | Mean F | Mean J&F | VLM calls | Calls per tracked frame |
|---|---|---|---|---|---|
| V2 passive (reference) | 56.48 | 45.46 | 50.97 | 0 | 0 |
| V3, real VLM | 56.12 | 45.04 | 50.58 | 76 | 0.019 |
| **V4-memory chooser** | 56.39 | 45.35 | **50.87** | 0 | 0 |
| **V4-vlm chooser (Gemini gemini-3.1-flash-lite)** | 56.38 | 45.34 | **50.86** | 78 | 0.020 |
| V4-memory_margin (post hoc, see below) | 56.43 | 45.37 | 50.90 | 0 | 0 |

Time: V4-memory costs about 5 s of search on top of V2 (2,851 s vs 2,846 s); V4-vlm is about 3,164 s (estimated as V2 time plus measured search and VLM waiting).

What each search did (labelled afterwards against the human masks; restarts are live reruns on the 18 videos, 37 expressions that have candidates):

| Chooser | Searches | Restarts | Correct | Wrong | Weak | No good candidate existed |
|---|---|---|---|---|---|---|
| memory | 79 | 15 | 5 | 7 | 3 | 10 |
| vlm | 78 | 27 | 6 | 16 | 5 | 7 |
| memory_margin (post hoc) | 80 | 9 | 3 | 4 | 2 | 12 |

(A restart is "correct" if the new mask overlaps the truth at IoU 0.5 or more, "wrong" below 0.10.)

**Honest reading.** **No improvement over V2** (50.87 and 50.86 against 50.97; single runs, within noise). The restarts that go wrong cancel the ones that go right. In each of V4-memory and V4-vlm, 7 restarts replaced a mask that was already good: for memory 2 ended better, 2 mildly worse and 3 were destroyed; for the VLM 5 were destroyed (for example gold-fish 0.91 to 0). The VLM reported confidence 0.9 to 1.0 on every answer, including the wrong ones, so its confidence does not say when it is wrong, and it restarted more often (27 against 15) and was wrong more often (16 against 7). The post-hoc margin gate (restart only if the pick beats the tracker's mask score by 0.10 or more, or the tracker mask is empty; added after seeing the results, so a diagnosis and not a result) blocked 3 destroyed restarts and also one good one, and gave 50.90. Its 4 remaining wrong restarts all happen with an empty tracker mask and in 3 of them the target is absent, so V4 needs an **abstain option** ("the target is not here, do nothing"); a VLM version of the margin gate was not run. Ref-DAVIS17 has only 4 of 61 targets that vanish (3 of them reappear), so it barely tests re-identification: H4 is undecided and must be tested on Long-RVOS or MeViS. Details: `results/v4_reid/`, `baseline_v0/V4_PLAN.md`, `baseline_v0/tools/run_v4.sh`.

## Task 6: MeViS and Long-RVOS subsets, and what the analysis shows

All numbers in this section are on **selected subsets, single runs** (no seeds to average), scored offline. They are not leaderboard results and are not comparable to published MeViS or Long-RVOS numbers. Oracle runs (ground-truth start box, best cached candidate) are diagnostic ceilings, never results.

| Subset | Videos | Sentences | Tracked frames |
|---|---|---|---|
| MeViS valid_u (official split with public masks), single-target sentences only | 12 | 213 | 10,744 |
| Long-RVOS valid (official split), one sentence per type (static, dynamic, hybrid) per video | 11 | 33 | 12,474 |
| Ref-YouTube-VOS 50-video slice. Label, use exactly: "Reserved subset from the training split - not official validation" | 50 | 176 | 4,916 (10-video VLM subset: 976) |

Subsets, budgets and hash seeds were fixed in `baseline_v0/TASK6_PLAN.md` (Amendments 2 to 5) before any model ran on them. Real Gemini calls (V3, V4-vlm) ran on **one video per dataset** (Amendment 5, at most 40 planned calls), so VLM findings are examples, not rates.

**Main findings (details and per-video tables in `baseline_v0/results/task6/`)**

1. **The loss is mostly at initial grounding.** The frame-0 top-1 Grounding-DINO box is the right object for 37.7% (MeViS) and 27.6% (Long-RVOS) of sentences; the right box is in the top-5 pool for 82.7% and 86.2%. Starting from the ground-truth box lifts J&F from 26.88 to 64.29 (MeViS) and 30.38 to 61.15 (Long-RVOS) (diagnostic ceiling).
2. **Candidate selection is inconclusive.** J&F for A0 (top-1), A1 (CLIP re-score), A3-5 and A3-10 (offline look-ahead), largest box: MeViS 26.88 / 27.06 / 32.16 / 31.51 / 28.16; Long-RVOS 30.38 / 37.77 / 35.12 / 33.58 / 26.85. The best arm changes with the dataset, no paired interval excludes zero, and no arm meets the claim rule of Amendment 6 item 10. A3 needs an extra offline SAM 2 pass (about 4,046 s on MeViS, 868 s on Long-RVOS).
3. **Failure type depends on the dataset.** Failure runs from the A0 start: MeViS 127 of 190 are initial grounding failures; Long-RVOS later failures are mostly re-identification (24 of 54 runs) and identity drift is 0. 62% of the later MeViS runs come from one video.
4. **Memory, passive TCS and memory re-ID gave no J&F gain** on these subsets (V1 minus V0: MeViS -0.95, Long-RVOS -0.44, intervals include zero) and cost about +21 to +54% inference time (peak memory about 0.7 to 0.8 GB for V0, about 1.4 GB for V2, about 1.7 GB for V4).
5. **Passive TCS is not a failure detector here:** detection AUROC 0.458 (MeViS) and 0.552 (Long-RVOS), not separable from chance.

6. **Ref-YouTube-VOS slice (not official validation):** 61 of 176 sentences (34.7%) have a first-object grounding failure by the sentence-level taxonomy. On the 10-video VLM subset (40 real calls against 976 tracked frames) V3 is -0.03 and V4-vlm is -0.55 J&F against V2 (differences under about 1 J&F are noise). The overlap of this slice with SAM 2's own training data is possible and not verified.

**Reading the V3 and V4 rows on Long-RVOS.** About 70 to 76% of the gap of V3 and V4-memory against V0 comes from one video (f6f82de62a); against V2 the V3 gap of -1.36 is entirely that video (leave-one-video-out gives 0.00; `cmp_longrvos_results_v3_gemini_events_abstain_vs_results_v2_passive.txt`). On MeViS, two videos (945c47a50243, ee6855dcefee) carry about 96% of the A3-5 gain, although the sign of A3-5 minus A0 holds in every leave-one-video-out recount on both datasets (Amendment 8).

**Known limits.** One run per setting; subsets chosen by a fixed hash rule; the wrong-pick coding (71 MeViS rows) was done manually by one coder and its independent blind re-code is not finished, so it is not reported as validated; MeViS 125 vs 127 failure-run count and leave-one-video-out recounts are open; the V3 and V4-vlm rows are one-video examples. A first run of the TCS failure-prediction tool on Long-RVOS had a frame-name bug; its output is kept as `tcs_fp_longrvos_INVALID_wrong_frame_names.*` and must not be cited.

**Open validation items (CPU only, no new GPU or Gemini runs needed).**
- Independent blind re-code of the 19 wrong-pick rows by a second coder; agreement and kappa are computed after that. Until then the wrong-pick coding is not reported as validated.
- 20 MeViS and 4 Long-RVOS wrong picks land on objects with no sentence in the subset; the explanation (objects present only in multi-target or unchosen sentences) comes from the builder code and still needs a data check.
- MeViS 125 against 127 failure-run count; leave-one-video-out recount without video 329909730c21 (62% of later MeViS runs); V3 and V4-memory intervals without f6f82de62a.
- Whether the saved candidate list is sorted by detector score (the meaning of "top-1").
- Literature: some full-text checks (Cutie, VISA, ViLLa) and number conflicts (VISA, ReferDINO) are open, so no "first" or "no one has done this" claim is made.

**Reproducibility.** Every analysis tool is in `baseline_v0/tools/`. The rule was to commit each tool before its numbers; there are exceptions: the A3 selection tool (commit `a56072f`) came after its outputs, and for a few analysis tools the output and the commit fall in the same minute or the output is about a minute earlier (listed in the evidence register, kept outside the repo). MD5 of 30 configs, 65 tools and the pipeline files: `baseline_v0/results/task6/analysis/md5_manifest_20261107.txt` and `md5_pipeline_20261107.txt` (they show the current file content, not content at run time). One tool copy differs between the repo and the run folders: `render_cases.py` (case pictures only, no scores). Plan and rule changes: Amendments 1 to 9 in `baseline_v0/TASK6_PLAN.md`.

Figures and their data: `baseline_v0/results/task6/figures/` (`make_figs.py` holds the typed-in values; captions in `FIGURE_CAPTIONS_AND_SOURCES.md`).

## Repository layout

```
CogR-VOS/
├── README.md
├── baseline_v0/        V0 to V4 code (V1 to V4 are layers added on top of the V0 pipeline; folder name kept for history)
├── results/            V0 to V4 result folders (small files only; large per-frame logs and predicted masks are not stored in git)
│                       (Task 6 results, analysis outputs and figures: baseline_v0/results/task6/)
├── literature/
│   └── README.md       57 papers by theme (titles, venues, takeaways); the PDFs are not stored in git
```

## Running V0

Run everything from inside `baseline_v0/`, where `config.yaml` lives. Details and flags are in `baseline_v0/README.md`.

```
stage 1  stage1_grounding.py         Grounding-DINO on frame 0    -> grounding/<video>.json
stage 2  stage2_propagation.py       SAM 2 video propagation      -> predictions/
stage 3  stage3_evaluate.py          J and F                      -> results/*.csv
stage 4  stage4_failure_analysis.py  drift / recovery taxonomy    -> failure_analysis.csv
         visualize.py                overlays and contact sheets
```

Stages 1 and 2 run as separate processes because the two models cannot be resident together on a 4 GB GPU. Grounding output is cached (top-5 boxes per video) so later variants reuse one frontend pass.

## Running V1

Run from inside `baseline_v0/`, after V0 stage 1 has written `grounding/` (V1 reuses that cache). The frozen V1 settings (K 4, delta 5, anchor_proto) are in `config_v1_final.yaml`.

```
python stage1b_embeddings.py --config config_v1_final.yaml    CLIP text and DINOv2 crop embeddings, cached -> embeddings/
python stage2_sttm.py --config config_v1_final.yaml           SAM 2 with the memory                      -> predictions_v1_final/
python stage3_evaluate.py --config config_v1_final.yaml       J and F                                    -> results_v1_final/
python stage2_sttm.py --config config_v1_final.yaml --no-sttm --pred-dir predictions_v1_check --results-dir results_v1_check
                                                              wrapper check: memory off, masks must equal V0
```

Stage 1b is a separate process from stage 2 for the same 4 GB reason as before. Add `--video NAME` (repeatable) to any stage to run only some videos.

## Running V2, V3 and V4

Run from inside `baseline_v0/`. These commands are the scripts' own usage, run by the author on a 4 GB GPU; V3 needs no GPU.

```
bash tools/run_v2_full.sh passive      V2 passive (or: gated)       -> results_v2_passive/
V3_SOURCE=v2_passive bash tools/run_v3.sh oracle                  V3 with the ground-truth oracle (CPU)
export GEMINI_API_KEY=...              key stays in the environment, never in files
V3_SOURCE=v2_passive V3_VLM_MODEL=gemini-3.1-flash-lite bash tools/run_v3.sh gemini    V3 with a real VLM
bash tools/run_all_tests.sh            unit tests (CPU, no dataset, no network)
```

V4 needs the V2 passive run and the candidate cache (made once by `python stage_candidates.py --events-csv results_v3_gemini_events_abstain/events_per_expression.csv`, in two passes because of the 4 GB GPU; see the header of that file) first:

```
bash tools/run_v4.sh off        safety check: masks must equal V2 passive
bash tools/run_v4.sh memory     memory chooser, no VLM, no key
export GEMINI_API_KEY=...       key stays in the environment, never in files
bash tools/run_v4.sh vlm        VLM chooser
bash tools/run_v4.sh oracle     ground-truth chooser: a ceiling, never a result
```

Answers from the VLM are cached on disk (`vlm_cache/`), so a rerun costs nothing and only failed calls are retried.

**Environment notes**
- WSL2 Ubuntu, stock cu126 PyTorch wheel, Python 3.10 or newer.
- Install SAM 2 with `SAM2_BUILD_CUDA=0` (the optional CUDA extension is where most installs fail).
- Use HuggingFace `GroundingDinoForObjectDetection`, not the IDEA-Research repo (no custom CUDA op).
- Evaluate at **480p**, with each object's first and last frame excluded, as the official DAVIS evaluator does. Full-resolution numbers compare to nothing published.
- Keep the dataset on the ext4 filesystem inside WSL, not `/mnt/c`.
- If HTTPS calls reset inside WSL, run `sudo ip link set dev eth0 mtu 1200`.

Model and dataset weights are not stored in this repo (see `.gitignore`).

## Metrics

Beyond J, F and J&F, the project reports finer instruments so that gains can be attributed:

| Metric | Measures | Hypothesis |
|---|---|---|
| DRE | Frames where the tracker latched onto the wrong thing | H2 |
| NRE | Frames wrongly declared absent | H2, H4 |
| ADQ | Quality of genuine absence detection | H4 |
| Recovery rate | Re-acquired at IoU >= 0.5 within 10 frames of reappearance | H4 |
| VLM calls per frame | Reasoning sparsity | H3 |

Definitions used in `failure_analysis.csv`: an **ID drift event** is IoU on the target below 0.10 while it is visible, and IoU above 0.50 on some other annotated object (contiguous frames count as one event).

## Datasets

| Dataset | Job |
|---|---|
| Ref-DAVIS17 | Development and controlled evaluation; no-regression evidence |
| Ref-YouTube-VOS | General R-VOS performance |
| MeViS | Motion and temporal language reasoning |
| Long-RVOS | Occlusion, disappearance, reappearance, recovery (where H1, H2, H4 are decided) |

Reporting rule: V0 to V4 numbers in the Ref-DAVIS17 tables come from the full Ref-DAVIS17 val split. Every Task 6 number comes from a labelled subset (MeViS valid_u subset, Long-RVOS valid subset, or the Ref-YouTube-VOS training-split slice) and a single run. The frozen `smoke` (6 videos) and `ablation` (15 videos) subsets exist only to speed up the inner loop and are stratified from ground-truth masks toward identity loss and recovery.

## Literature

57 papers listed in `literature/README.md`, grouped by theme: referring VOS, Grounding-DINO, SAM 2 and tracking, memory-guided VOS, VLM-guided VOS, and event-driven reasoning. The closest training-free rival is AL-Ref-SAM 2 (74.2 J&F on Ref-DAVIS17, reasoning once per clip on a fixed schedule).

## Compute constraints

Development runs on a 4 GB RTX 2050 under WSL2. This shapes the design: no two large models co-resident, SAM 2 tiny only, an API-based VLM, and disk-cached stages. V5 (VLM on every frame) and V6 (VLM once per clip) were planned and have not been run; full Long-RVOS runs and the V5 always-on comparison were planned for Kaggle T4 GPUs.
