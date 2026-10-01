# Heart-rate training protocol

## Authoritative report and contribution

Source: `midterm_grad_research_report_mekan (1).docx`, Methods III.7–8, SHA-256 `925b0f971db2336142fdd680dc03fec042d14c58914b920f72cadce10d63993e`. A byte-identical local copy is in ignored `data/research_docs/`. The attached report is unchanged. This protocol makes its unspecified implementation choices explicit; those choices require validation and are not results.

The research question is whether explicit sample-level artifact rejection changes HR error and usable coverage relative to the **same estimator without artifact removal**. The project implements/trains its HR regressor. TinyPPG's published segmentation architecture and source remain external, attributed to Zheng et al. Public data is attributed to Reiss et al. No claim of a novel CNN architecture, reproduced author accuracy, or improved HR performance follows merely from writing or training this code.

## Primary input and reference

- PPG-DaLiA S1–S15, native 64 Hz wrist BVP, 30-second/1,920-sample windows, 15-second stride.
- Third-order 0.9–5 Hz Butterworth bandpass with zero-phase filtering per window; per-window Min-Max scaling. No cross-subject fitted preprocessing statistics.
- ECG-derived public HR labels cover 8-second intervals shifted by 2 seconds. A window's target is the median of finite 40–220 BPM labels whose interval centers fall inside it; at least five labels are required. Filter band, stride, aggregation and eligibility limits must be reported. In particular, the report's 0.9 Hz low cutoff can attenuate pulse fundamentals below 54 BPM; the spectral comparator is subject to the same input filter.
- Windows with nonfinite/flat PPG or insufficient reference labels are excluded before either inference path. Preparation logs eligibility counts, archive fingerprint, subject identity and preprocessing version. Unversioned historical caches must be regenerated.
- ECG is target/reference only. The CNN receives only PPG; synchronized acceleration is retained by the collector but is not part of this starting architecture.

## Starting HR architecture

Four Conv1d/ReLU stages with channels **16, 32, 48, 64**, kernels **15, 9, 7, 5**, stride 2 each; masked global average pooling; Linear(64,32), ReLU, Linear(32,1). No recurrent unit, attention, gated branch or BPM classification head. The scalar output is unbounded BPM. Fixed target scaling is `(BPM - 100) / 40`; Smooth-L1 loss uses beta 0.25 in scaled units.

Variable-length accepted crops are padded only for batching. Length masks exclude padding after every convolution and during pooling. Batched and individually evaluated crops must agree. Crop amplitudes retain the original full-window normalization, so TinyPPG and HR share preprocessing.

Development defaults: AdamW, HR learning rate 0.001, weight decay 0.0001, batch size 64, 40 epochs maximum, validation-MAE early stopping with patience 6, gradient norm limit 5, seed 42. These are starting choices, not evidence of optimality. Freeze all settings before confirmatory test-fold evaluation. Add a GRU/attention extension only if training-side validation justifies it, as a separately declared experiment.

## Subject separation and detector provenance

For test subject Si, the next subject cyclically is validation, and the other 13 subjects train. Both stages use this same separation. Detector and HR weights are newly fitted per fold. No held-out signals, artifact annotations, ECG targets or errors choose architecture, checkpoints, thresholds or minimum duration. Held-out artifact annotations are read only for final segmentation reporting.

The framework requires one NPZ for every S1–S15 containing `subject_id`, `fs=64`, `x`, binary `artifact_mask` and `start_s`. Annotated inputs and timestamps must identify exact prepared HR windows; a reviewed subset per subject is sufficient, and **1 means artifact**. Detector training/calibration and segmentation metrics use those annotated subsets. HR training, paired HR error, and coverage use all eligible PPG windows; annotation coverage is reported separately. Merely naming files after subjects is insufficient provenance. `annotation_manifest.json` must record:

```json
{
  "fs": 64,
  "mask_polarity": "1=artifact",
  "preprocessing_version": "ppg-dalia-64-or-25hz-window-v2",
  "annotation_source": "identify the real annotation dataset/version or recording source",
  "labeling_method": "describe how sample masks were produced and checked",
  "alignment_reviewed": true,
  "subject_sha256": {"S1": "actual file digest, with entries for S1-S15"}
}
```

Set review metadata only after real labeled-trace checks. Both clean/artifact classes must occur in validation masks. Current author arrays lack usable subject IDs and cannot establish strict fold independence. Historical 64/25 Hz pretrained detector weights are archived and have no route into the confirmatory runner.

TinyPPG's external architecture is fitted here using binary cross entropy on its segmentation probabilities, exposed as logits by the adapter. This is an explicitly documented project training adaptation, **not a reproduction of the author's full contrastive-training/pruning recipe**. Record source/annotation hashes and detector history. The local source is byte-identical to author revision `812ad6c88ddfca6d199531dd5f36987989bc78eb`, recorded in `data/external/tinyppg/SOURCE.json`. At the current configuration the unpruned detector has 416,830 parameters; the HR CNN has 33,233. This does not reproduce the paper's smaller pruned deployment model. The source adapter resizes output only if the author network's sample count differs; this requires visual sample-alignment review before using the annotations in a final experiment.

## Detector-first training and acceptance

1. Train TinyPPG using the 13 training subjects; early-stop on validation segmentation loss. Detector defaults: AdamW, learning rate 0.001, weight decay 0.0001, batch size 16, maximum 30 epochs, patience 6, seed 42.
2. On the reviewed annotated validation subset only, search artifact-probability thresholds 0.3/0.5/0.7/0.9/0.95 and minimum contiguous clean duration 8/12/16 seconds. Choose the operating point with the lowest reference artifact fraction inside accepted crops, subject to the predeclared minimum validation window coverage. Ties prefer sample-level artifact F1, then coverage, longer minimum duration, and lower threshold. This selection uses validation artifact labels and occurs before HR training.
3. The default minimum validation coverage is 50%, configurable before final evaluation. It is a provisional research operating constraint and needs justification in the paper. If no candidate meets it, stop; do not hide the failure or fall back to an uncalibrated threshold.
4. Freeze detector parameters and acceptance settings. In each eligible window, select the longest contiguous region whose artifact probabilities are below the threshold. Reject windows without sufficient accepted duration. Do not concatenate separated pieces into a fictitious continuous waveform.
5. Train HR on accepted **training-subject** crops. Early-stop on accepted validation crops. The raw-CNN preliminary control trains on full windows and has a separate experiment identity; it is not substituted for this primary framework.

Both paths predict the same original 30-second ECG-derived window target. The crop is partial evidence for that target; its local HR is not assumed identical during rapid HR changes. This is a declared modeling limitation. Preserve crop location/duration, keep the original reference identical for the paired test, and discuss the limitation rather than relabeling held-out targets according to the selected crop.

## Final evaluation

With both stages and acceptance settings frozen, evaluate each held-out subject once. The **same HR checkpoint** produces full-window baseline predictions and accepted-crop framework predictions. Report:

- Baseline MAE/RMSE on all eligible windows.
- Baseline MAE/RMSE on exactly the accepted subset.
- Framework MAE/RMSE on that identical subset; paired comparison isolates the inference change with fixed estimator weights.
- Accepted/rejected counts, window coverage, retained-sample fraction and crop durations.
- Segmentation accuracy, precision, recall and artifact F1 against held-out masks; undefined metrics stay null.
- HR/detector parameter counts and completed-device offline latency for raw and combined paths, with hardware and batch settings.
- Each subject's results, unweighted means and population standard deviations of subject MAE/RMSE, and the number of subjects with accepted predictions. A zero-coverage subject is reported and not silently assigned zero error.

The spectral peak estimator is a separate sanity comparator on the same prepared PPG. Its estimate is never an HR-network input or initialization. Avoid calling prepared PPG "unfiltered": both paths share bandpass/normalization; the baseline omits only artifact removal.

Every run stores source/data fingerprints, report fingerprint, split, seed/settings, checkpoint provenance, epoch history, calibration and per-window predictions. A full raw-only result cannot set `framework_complete`. Partial/capped/explicit-development runs remain nonfinal. Full public evidence requires all 15 framework folds with frozen settings and verified annotation provenance; pooled-window error alone is insufficient.

## Separate 25 Hz watch study

Public-to-watch preparation resamples native PPG-DaLiA to 25 Hz as a separately named experiment. The new checkpoint's architecture and rate must match; old model weights are refused. Galaxy Watch green PPG remains 25 Hz (750 samples/window), with Polar H10 ECG near 130 Hz as reference. Audit timestamps, usable PPG, effective rates, gaps, overlap, event markers and final transfer. Candidate R peaks and raw ECG traces need review before final local results.

First assess a fixed public-trained 25 Hz model on watch people without fitting on those people (`watch_train --mode external`). Fine-tuning is a distinct participant-disjoint study (`--mode fine-tune`), with one validation person and at least three people total; multiple sessions from one person remain together. Watch results are reported separately from public LOSO. The current watch runner is a raw-CNN path. Artifact-aware watch assessment requires a separately validated 25 Hz detector and annotations; removed historical weights cannot substitute for that work.

## Recovery and present evidence boundary

The previous code is recoverable through Git tag `pre-hr-estimator-reset-20261002`. Old prototypes, caches, unverified detector weights and smoke results are preserved outside the active workspace in `C:\Users\user\Desktop\Grad Research Archive\20261002-reset`. Raw public data, participant/device recordings and the active collector are preserved.

Software checks and development fits verify implementation behavior. They do not establish HR accuracy, detector quality or successful recruitment-ready recording. Real subject-provenanced artifact annotations and a final 15-fold framework experiment are still required. The inspected watch pilot lacks ECG reference, so transferred nonzero PPG is not a scientifically usable labeled training session.

Reset verification on 2026-10-02: 13 focused tests passed, including crop padding invariance, detector-first/frozen training, subject/window annotation alignment, and separation of external watch assessment from participant-disjoint fine-tuning. Both public caches contain all 15 subjects and 8,612 windows. Regenerated arrays match every preserved prior cache (15 native-rate subject caches and the one prior 25 Hz cache). Bounded 64/25 Hz raw-control fits completed with finite predictions and remain marked development; the author adapter passed a synthetic forward/backward check without saving detector weights. Inspect `runs/rebuild_validation64/rebuild_audit.json` for the data/split preservation audit. These checks do not constitute a final framework result.

## Sources

- Reiss et al., [PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg) and its dataset readme.
- Zheng et al., [Tiny-PPG paper](https://arxiv.org/abs/2305.03308) and [author repository](https://github.com/SZTU-wearable/Tiny-PPG).
