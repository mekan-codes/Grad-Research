# PPG heart-rate research

## Paper preparation checked 5 November 2026

The [manuscript draft](paper/manuscript.md), [PDF review copy](output/pdf/ppg_pilot_manuscript.pdf) and [remaining submission work](paper/READINESS.md) now describe the completed watch development study. Saved per-window comparison metrics, recorded training-source hashes, all nine watch inputs, all fifteen public caches and the provisional annotation lock were rechecked; `paper/evidence.json` records the audit and `paper/build_paper.py` reproduces it. The draft reports smaller/faster laptop computation but no accuracy benefit from TinyPPG over the matched neural controls. It is not submission-ready: human annotation/reference review, detector provenance, consent/ethics records, study scope and author/venue decisions remain open. No new training or external submission was performed in this preparation pass.

## TinyPPG mask audit: provisional visual assessment, 2026-11-03

An exploratory audit is complete in [runs/tinyppg_mask_audit_20261103_213548](runs/tinyppg_mask_audit_20261103_213548/). **These are assistant-created visual annotations, not independently human-reviewed ground truth. They are ineligible for model training.** No detector/HR weights, preprocessing, ECG targets, partitions or operating thresholds were changed. No new training was started.

Six nonoverlapping 30-second excerpts were selected at fixed time strata from each person's named validation session: Mekan-session4, Danny-session4 and Ibod-session2. The assistant viewed all 18 excerpts (nine minutes), including raw/prepared PPG, ECG and acceleration context, plus local magnifications where needed. Detector outputs, activities, identities and HR-model errors were hidden during annotation. Historical model behavior was already known; this was not a fully independent blind study. The labels and plot/input hashes were locked before opening cached detector scores.

Two-second visual labels distinguish clearly pulse-resolved signal (C), dominant pulse-obscuring artifact (A), and uncertain/mixed intervals (U). Movement, polarity, raw baseline drift or low amplitude alone were not grounds for an artifact label. Of 270 bins, 102 were C, 111 A and 57 U; uncertain bins are excluded from binary agreement metrics. This coarse rubric does not establish sample-level boundary accuracy or identify every mild artifact in the published segmentation task.

At threshold 0.5, original versus inverted input marked **71.6% versus 17.6% of visually usable bins** as artifact; inverted input detected 93.7% of the definite artifact bins. This supports the existing polarity adapter, but does not establish independent detector accuracy. The inverted-input usable-bin rejection rates varied substantially: P001 2.4%, P002 57.9%, P003 14.6%.

| Inverted-input artifact threshold | Definite artifact bins detected | Crops passing the 12-second gate | Visually usable seconds retained | Visible artifact seconds retained |
| --- | ---: | ---: | ---: | ---: |
| 0.5 | 93.7% | 4/18 | 107.52 / 204 | 0 |
| 0.95 | 59.5% | 7/18 | 161.92 / 204 | 0 |
| 0.99 | 35.1% | 11/18 | 174.00 / 204 | 51.20 |
| 0.995 | 24.3% | 12/18 | 186.00 / 204 | 63.72 |

The crops also retain uncertain signal: 2.92, 20.12, 38.80 and 46.20 seconds, respectively. At 0.99/0.995, visible artifacts constitute 22.7%/25.5% of retained time with definite labels. Zero definite artifact in the small 0.5/0.95 crop subsets does not guarantee artifact-free crops elsewhere. The 50% coverage requirement used in previous HR calibration may favor overly permissive masks; this is a hypothesis from this audit, not a newly selected threshold or a demonstrated cause of the HR error gap. Threshold 0.5 is a reference, not a proposed replacement.

Review [mask_examples.png](runs/tinyppg_mask_audit_20261103_213548/mask_examples.png), [audit_summary.png](runs/tinyppg_mask_audit_20261103_213548/audit_summary.png), and [annotation_sheet.png](runs/tinyppg_mask_audit_20261103_213548/annotation_sheet.png). The example cases were selected by their visual labels, not detector scores. `blind_page_01.png` through `blind_page_09.png` and four `blind_zoom` pages contain the original score-hidden views. [human_review.csv](runs/tinyppg_mask_audit_20261103_213548/human_review.csv) contains 270 intervals with source/session identifiers, frozen provisional labels, notes and blank reviewer fields; it contains no model scores and the exporter refuses to overwrite it. For a less biased human pass, view the blind plots before reading the provisional labels or overlays. Preserve the locked version and record human corrections separately.

Next, have a human reviewer verify the waveform labels before using them as reference masks. Then predeclare quality/coverage calibration criteria using only the relevant training-side subjects, freeze the detector/gate, and train the HR model on accepted crops as the report specifies. These three people have already been inspected and remain development data; this audit is not a new held-out evaluation. The 213 definite bins are correlated observations, not 213 independent participants. No threshold is selected from this pilot. [summary.json](runs/tinyppg_mask_audit_20261103_213548/summary.json), `bin_metrics.csv`, `crop_audit.csv`, the locked annotations and `audit.py` record the comparison and provenance.

## Current paper-aligned watch experiment: input polarity

The primary method remains **frozen TinyPPG -> accepted contiguous crop -> compact HR CNN**, with abstention when too little signal remains. ECG remains reference-only. Filtering, 25 Hz / 750-sample windows, sample timing, targets and participant/session partitions are unchanged. The full-window quality-pooling experiment below is exploratory and did not improve accuracy.

**Completed 2026-11-03 04:08:28 KST**, launched 03:04:54 KST: `runs/paper_polarity_20261103_030238/`. Both the compact watch pipeline and **standalone CorNET** were retrained using their verified public HR weights. All three outer watch folds completed; the training error log is empty. `job.py` records exact commands/checks, `job.json` records status, and `training.log` prints epochs. The numeric review and plots completed at 04:17:33 KST after fixing the review script import path. Previous data and weights remain intact.

The new input-adaptation hypothesis was supported on identical training-side validation windows: inverting normalized watch PPG reduced frozen-public-CNN MAE from 16.05/18.16/15.24 to 9.14/7.05/8.21 BPM across the three excluded-person folds. Frozen public CorNET also improved in every fold. These are transfer diagnostics, not final watch scores or proof of physical sensor polarity. See `runs/paper_crop_20261103_022119/orientation_validation.json`.

`--watch-polarity validation --polarity-reference PUBLIC_RAW_CNN.pt` compares original versus `1-x` using only the other people's named validation sessions and one fixed public-only raw CNN. Ties preserve the original polarity. It applies the selected transform identically to training, validation and test PPG and to both TinyPPG and the HR estimator. CorNET receives the **same adapter decision and full prepared PPG**, without TinyPPG masking or training-data rejection. The comparison verifies that both methods used identical polarity, windows and ECG targets. This is a documented sensor-adaptation choice within the report's separate 25 Hz custom study, not a claim that polarity inversion was specified in the native-64-Hz public protocol.

For each outer watch fold, candidate crop pipelines use thresholds **0.95, 0.99, 0.995** and minimum durations **8, 12 seconds**. Select minimum accepted-window validation MAE subject to a declared **50% validation-coverage floor**; infeasible candidates do not train. All choices exclude the outer test person. The floor is not a guarantee of test coverage or segmentation correctness. Public HR initialization uses S1-S14 fitting/S15 validation; the public crop initializer uses 0.99/eight seconds. Watch LR candidates, full/head strategies, optimizer and early stopping are identical for the proposed model and standalone CorNET. The proposed method has extra rejection-setting trials; equal total validation-search budgets are not claimed.

`comparison.csv` pairs methods on identical windows and targets. **34 software tests passed**, including polarity selection without the test person, unchanged targets/timing, crop calibration, infeasible-coverage refusal, checkpoint identity, padding and frozen detector behavior. The existing training entry point remains `hr_research/watch_train.py`.

On the same **519 accepted windows**, mean participant errors are:

| Method | MAE (BPM) | RMSE (BPM) |
| --- | ---: | ---: |
| Primary TinyPPG -> crop CNN | 8.76 | 12.65 |
| Separately trained raw CNN | 8.32 | 12.34 |
| Same crop-trained checkpoint, full input | 8.19 | 11.77 |
| Standalone CorNET | 7.86 | 11.77 |

TinyPPG coverage is **519/1,069 = 48.6% pooled**: P001 70.1%, P002 24.9%, P003 63.3%. The validation coverage floor does not guarantee test coverage. Classical peak detection returns estimates in **467** accepted windows: on those exact windows the proposed pipeline scores **8.12 BPM MAE**, versus **14.80** pulse peaks, **15.73** spectral and **7.11** standalone CorNET. CorNET's `raw_bpm` is its baseline output; its unused `combined` fields are not an abstention result.

The input adapter improves the raw CNN on the identical full 1,069-window cohort from **11.39 to 9.14 BPM** mean participant MAE; corrected CorNET scores 9.30 BPM there (RMSE 13.24 CNN versus 12.95 CorNET). On the 443-window intersection shared with the preceding calibrated, original-polarity crop run, the proposed pipeline improves from **10.24 to 8.67 BPM** mean participant MAE. The old fixed-0.95 crop comparison uses a smaller 264-window intersection, 10.04 -> 6.49 BPM. These are explicitly intersection-only development comparisons, not new independent confirmation.

The primary crop pipeline **has not demonstrated a benefit over the matched no-removal neural controls**. It does beat the training-free baselines on their common cohort. Keep both findings. The same-checkpoint crop-versus-full result is the paper's important artifact-removal ablation; a better overall regressor or selective coverage alone does not establish that TinyPPG removal improves HR.

`results_review.png` and `learning_curves.png` show test comparisons, coverage, compute time and selected epoch histories. Curves use each stage's own validation subset; they are optimization diagnostics. `validation_target_interval_audit.json` reproduces all 356 unique validation ECG targets exactly. Across 425 accepted validation-crop observations, median ECG HR difference between crop and full interval is 0.00075 BPM, p90 3.04 BPM; 19 exceed 5 BPM. Different valid reference intervals may summarize different HR; labels remain unchanged and this does not prove the cause of model errors.

`--segmentation-only-detector` skips TinyPPG's unused contrastive projection branch, preserving its learned segmentation weights. Real checks reproduce all **1,069 cached watch probability windows exactly**, and direct inverted-signal checks are exact too. The full TinyPPG checkpoint contains 416,830 parameters; the segmentation-only wrapper retains **87,486**, making **120,719** retained TinyPPG+CNN parameters versus 257,601 for this CorNET implementation. This removes a training-only head, not learned-channel pruning. The [Tiny-PPG paper, Section 2.2.2](https://arxiv.org/pdf/2305.03308) also removes that head at inference. The completed interleaved CPU benchmark uses 72 accepted windows (24/person), batch one, two threads and three passes (216 timings/method), after training. Median/p95 are **7.80/11.22 ms segmentation-only TinyPPG+CNN**, **15.89/22.42 ms the same trained pipeline with its unnecessary training head**, versus **11.61/15.33 ms standalone CorNET**. Timings include raw-buffer interpolation, filtering/MinMax, fixed polarity, detector/crop and HR inference; they exclude acquisition waiting, transport, I/O, loading and all phone/battery behavior. Raw-buffer preprocessing reproduces saved inputs exactly, crop bounds match, the two TinyPPG runtime variants give identical BPM, and saved-model prediction differences stay below 0.000016 BPM. Full details are in `pipeline_latency_cpu.json/.csv`. Faster computation does not imply continuous fresh output: the longest observed gap between successive successful estimates is **855 seconds**, with a 30-second initial history and 15-second scheduled step.

Parameter counts refer to different things during head-only fine-tuning:

| HR estimator | Complete model | Trainable output head when encoder is frozen |
| --- | ---: | ---: |
| Project CNN | 33,233 | 2,113 |
| Standalone CorNET | 257,601 | 129 |

The earlier 2,113-versus-129 figures describe trainable heads, not total model size. The fixed public CNN used to select polarity is a validation-time reference and is not an additional network in the deployed HR pipeline.

The preceding `runs/paper_crop_20261103_022119/` experiment completed all three original-polarity CNN folds. Its GRU arm was intentionally stopped during public pretraining after the polarity diagnostics gave stronger evidence for addressing input transfer first. Its partial files are preserved and marked superseded; no completed CNN-versus-GRU selection result is claimed. The optional GRU(24)/attention code, explicitly allowed by report Section III.7, remains available for later validation.

The report's planned **native-64-Hz public 15-fold LOSO remains incomplete**: the TA bundle does not identify excluded public participants. The present study is the separate 25 Hz custom adaptation, using already inspected watch people as development data. Untouched confirmation is still needed. No app implementation, new top-level runner or additional notebook was added.

## Completed exploratory full-window quality pooling

**Completed 2026-11-03 01:06:53 KST:** `runs/tinyppg_quality_20261103_003246/`, launched 00:41:22 KST. Three outer watch folds completed without logged errors. All-window mean-participant MAE is **12.80 BPM quality pooling**, **11.39 BPM raw CNN**, versus **10.41 BPM standalone CorNET**. It did not establish an accuracy improvement. Subsequent training-side validation diagnostics also show worse quality-weighted than raw/uniform pooling in every fold. Existing data, checkpoints and completed runs are preserved.

TinyPPG and HR require different training targets: TinyPPG predicts sample-level artifacts, while the HR estimator predicts ECG-derived BPM. The TA's TinyPPG remains frozen here; only the HR CNN is trained. Fair evaluation requires excluding held-out participants from every learned stage, not using an identical loss or optimizer for different tasks. Independent public 15-fold LOSO still needs the TA checkpoint's training-participant membership or fold-specific detector weights. The custom watch folds are development results because these people have already been inspected.

The new `--hr-input quality` mode keeps every **30-second / 750-sample** prepared PPG window and its matching original ECG target. Clean scores are `1 - TinyPPG artifact probability`, detached from HR gradients. Each convolution averages these scores over its valid receptive field; the resulting 47 feature weights control the final weighted pooling. There are **33,233 HR parameters**, unchanged from the full-window compact CNN. All-zero quality falls back to uniform pooling and is flagged in predictions; a numerical BPM output does not certify a reliable signal. No sample-level artifact ground truth is available for validating TinyPPG segmentation on the watch recordings.

This is a declared **variant of the paper's accepted-crop method**: it preserves the pulse timeline and matching target interval rather than selecting a shorter crop. Preprocessing, ECG labels and participant/session separation are unchanged. The legacy threshold 0.95 / eight-second gate is retained only as a diagnostic subset; it does not threshold the continuous pooling weights or reject training windows in quality mode. `mask_alignment_review.png` shows training-side validation examples and projected feature weights, not verified artifact labels.

The run trains both a full-window raw CNN control and the quality-weighted CNN on public S1-S14 (S15 validation), then selects learning rate and full/head fine-tuning on the named training-side watch validation sessions. The quality checkpoint is also evaluated with uniform weights to isolate the pooling effect without changing its learned weights. Standalone **CorNET receives no TinyPPG input**. Its existing results in `runs/tinyppg_cnn_t095_20261102_194318/results/cornet/` are retained: prepared-data fingerprints, public and watch partitions, optimization budget and selected checkpoints were checked; sampled inference reproduced saved predictions exactly for all three people. CorNET is not retrained in this run. Compare identical windows and report per-person as well as macro errors; numeric availability must not be reported as validated reliability.

Implementation: `hr_research/model.py` (`QualityWeightedHR`), with fitting and inference in the existing `training.py` and `watch_train.py`. The existing `notebooks/Train_HR_Colab.ipynb` retains `HR_INPUT='quality'` as an optional exploratory setting, with acceptance calibration disabled. **28 tests passed** at implementation, covering sample alignment, padding, uniform/zero-quality behavior, frozen detector gradients, checkpoint identity and an end-to-end public-pretraining/watch-fold quality fixture. No app changes were made for this experiment.

## Agreed primary comparison and next step

The intended research comparison is the **complete TinyPPG -> our HR pipeline versus standalone CorNET**. The future phone app is a deployment goal; no app implementation or install was performed in this review. Model development should demonstrate accuracy, estimate coverage/freshness and complete-pipeline latency before claiming a fast, accurate continuous service.

Current local CPU latency was measured in `runs/tinyppg_cnn_t095_20261102_194318/results/pipeline_latency_cpu.json` and `.csv`: 72 distinct accepted watch windows, balanced 24 per person, three timed passes (216 measurements per method), batch one, two CPU threads, interleaved method order after warmup. Each timed call includes raw-buffer interpolation to 25 Hz, the existing bandpass/normalization and the entire method. Median/p95 are **21.7/42.3 ms TinyPPG+our HR**, versus **15.3/32.6 ms standalone adapted CorNET**. All sampled raw preprocessing replays matched saved inputs exactly; inference matched saved predictions within 0.000008 BPM. This is laptop CPU timing, not phone latency or battery proof. Acquisition waiting, watch batching/transport, disk I/O, loading, phone runtime conversion and display are excluded. CorNET includes its documented internal 25->125 Hz adapter. Parameters total 450,063 versus 257,601 for standalone CorNET; the supplied TinyPPG is unpruned.

Responsiveness also depends on the 30-second history, current 15-second step, watch delivery and abstentions. In the saved eligible-window sequence the longest observed interval between successful estimates in one session is 660 seconds; this is not model-computation latency. Any future app should show estimate age and unreliable-signal status instead of treating a held last value as a fresh measurement. First investigate TinyPPG mask transfer and test a time-preserving quality-aware HR variant; then optimize/export the selected model and benchmark the complete path on the target phone. Shorter windows or a causal streaming filter change the trained signal contract and need separate validation. The existing per-completed-window sosfiltfilt pipeline can be replayed on a past-data buffer, but it should not be silently replaced by a single-pass filter.

Research Logger now includes a **Live heart rate** screen. A paired Galaxy Watch streams green PPG to the phone, which estimates BPM locally using the full-window CNN by default. The optional TinyPPG mode uses the P003 fold's crop CNN and can skip a reading when it finds no accepted segment. The first estimate needs 30 seconds of continuous PPG. Subsequent estimates are recomputed as watch batches arrive, up to once per two seconds of new samples.

From the repository root, run `python The-app/tools/export_live_models.py` with the local checkpoints, prepared data, TinyPPG bundle, and Python ONNX dependencies available. The exporter verifies the models against PyTorch on the held-out P003 windows and writes the ignored Android assets. Then build both APKs with `.\gradlew.bat :app:assembleDebug :wear:assembleDebug` from `The-app`. Use the phone APK for the device's CPU architecture, typically `app-arm64-v8a-debug.apk`. Open Research Logger on both devices and choose **Live heart rate** on the phone. Physical streaming, device latency and battery use still need validation.

**Completed training round:** `runs/tinyppg_cnn_t095_20261102_194318/`, launched **2026-11-02 19:43:18 KST** and finished **22:43:44 KST** (about three hours), with no recorded errors. The process is no longer running. The controlled change is a fixed **0.95 artifact acceptance threshold**, versus the saved 0.5 reference, with the eight-second minimum crop unchanged. Higher threshold is more permissive, not higher clean-signal confidence. This is a coverage-oriented sensitivity experiment motivated by training-side validation, not a claimed optimum or detector segmentation calibration. It retains 25 Hz preprocessing, architecture, ECG targets and watch participant/session splits.

The run verifies/reuses the public full-window compact/CorNET checkpoints from `runs/matched_hr_20261102_093803/results/`. It trains a **fresh compact public crop HR checkpoint for 0.95**, rather than silently reusing crop weights trained at 0.5. Public HR fitting uses S1-S14, with S15 validation. It then runs all three watch outer LOSO folds; the compact raw/crop paths and standalone CorNET each select full/head fine-tuning and LR from validation. TinyPPG stays frozen; CorNET, PPG pulse peaks and spectral baselines receive full prepared signals. Public pretraining is not presented as 15-fold public LOSO. All test people have previously been inspected, so the run remains development and needs later untouched confirmation.

`job.json` stores the exact command and hypothesis; `training.log` prints epochs; `errors.log` captures failures. Results go under `results/compact/` and `results/cornet/`, with `results/comparison.csv` after completion. Pretraining summaries distinguish reused paths from paths trained in this run and retain checkpoint source paths/hashes. The previous runs, weights and data are preserved. **25 tests passed**, including partial checkpoint reuse after changing the TinyPPG threshold and standalone-baseline behavior. The notebook exposes TINYPPG_THRESHOLD and MIN_CLEAN_SECONDS; its reuse setting is optional for Colab.

Latest result review: threshold 0.95 accepts **330/1,069 windows (30.9%)**, versus 98/1,069 (9.2%) at 0.5. On the same 330 accepted windows, mean participant MAE is **10.49 BPM TinyPPG/crop CNN, 8.41 BPM standalone compact CNN, 7.54 BPM standalone CorNET**, and 17.10 BPM spectral. Pulse peaks return estimates in 324 of those windows: proposed CNN 10.48 versus peaks 16.16 BPM on that identical subset. TinyPPG therefore has not established an accuracy benefit over the stronger full-window neural controls. Comparing 11.39 BPM over all windows directly with 10.49 on the accepted subset would conflate rejection with estimator improvement.

A matched threshold/model review is in `results/threshold_review.csv`: on the original 98 accepted windows, the new crop pipeline improves from 11.16 to 9.37 BPM, but the full-window compact CNN scores 7.08 BPM there. The paper's same-checkpoint ablation on the new 330-window cohort scores 10.11 BPM using full inputs versus 10.49 with crops. This separates cropping from separately trained-model differences. `results/results_review.png` visualizes coverage and the matched neural comparison.

Additional read-only diagnostics are saved in `results/validation_input_ablation.csv`, `results/crop_reference_audit.csv` and `results/crop_reference_audit_summary.json`. All 330 original whole-window ECG targets reproduce from source; no source samples, labels or weights were changed. The median absolute difference between the existing whole-window target and the selected crop's ECG HR is 1.17 BPM (90th percentile 4.58); 29/330 exceed 5 BPM. This is a potential target-interval limitation, not proof that it causes the model gap. Validation input ablations retain each outer test person excluded.

That review motivated the full-window quality-pooling experiment described above. Keep ECG target intervals, preprocessing and standalone baselines fixed; inspect detector masks on training/validation examples and use validation for model selection. This remains a candidate hypothesis, not an established improvement or architectural novelty claim.

The primary proposed method is **TinyPPG -> our compact HR CNN**, as in the report. Future benchmark runs apply TinyPPG only to the compact-model path. CorNET is pretrained/fine-tuned on full prepared PPG, without TinyPPG filtering; peak detection and spectral estimation also remain standalone. The full-window compact CNN is the no-TinyPPG ablation. Baselines may be scored on the same accepted windows for paired error comparisons while retaining their original full-window inputs. Historical TinyPPG+CorNET outputs are preserved as exploratory results, not part of the primary baseline protocol. The runner and end-to-end tests enforce the standalone baseline policy, including checkpoint reuse that does not depend on TinyPPG settings for CorNET.

The existing notebook now defaults to MODE='benchmark' for this primary comparison. MODE='tinyppg-peaks' keeps the peak-estimator alternative as an additional ablation, not the primary model.

Compatibility audit: **all 8,612 public and 1,069 custom prepared windows** are finite/non-flat, one-channel, 25 Hz, 30 seconds/750 samples, with 15-second stride, the shared 0.9-5 Hz filter and per-window [0,1] MinMax scaling. Public BVP is resample_poly-downsampled 64->25 Hz; watch samples are interpolated onto a 40 ms timestamp grid. Both targets are ECG-derived BPM over the window, but public eight-second label aggregation and watch R-R aggregation are different reference constructions. Sensor hardware, pulse morphology, activity mix and HR distribution are not identical: prepared median HR is 85.19 BPM public versus 97.59 BPM custom. Matching the input contract enables transfer; it does not certify equivalent signal quality or detector calibration. Keep dataset scores separate.

The next acceptance diagnostic completed in `runs/tinyppg_validation_20261102_v1/`: five thresholds (0.3, 0.5, 0.7, 0.9, 0.95), minimum clean crop fixed at eight seconds. For each watch outer fold it uses only the other two people's named validation sessions and that fold's already trained full-window compact CNN as a fixed proxy. It checks checkpoint partition provenance and reuses frozen detector probabilities. No new HR model is trained, no held-out test predictions are computed, and no threshold is automatically selected. At threshold 0.5 validation coverage ranges 2.9-13.9%; at 0.95 it ranges 22.3-43.0%. `validation_curve.csv` and `validation_curve.png` show error versus coverage on the changing accepted subsets; these are proxy validation results, not final crop-model test results.

Next: review the validation error/coverage trade-off, define the operating-point criterion, fix the acceptance setting before further held-out evaluation, then train the proposed crop CNN and compare with the standalone baselines. Current watch evaluation rotates P001/P002/P003; per-fold acceptance selection must exclude that test person. Public S1-S14/S15 is only pretraining/validation. Strict independent public 15-fold LOSO remains contingent on verifying the TA detector's training-subject exclusions or obtaining fold-specific detector weights. Repeatedly inspected watch test people remain development data; later confirmation requires untouched recordings/participants. Checks: 25 tests passed.

```powershell
& 'C:/Users/user/anaconda3/python.exe' -X utf8 -m hr_research.watch_train data/prepared/watch25 --mode tinyppg-validate --tinyppg-package data/external/tinyppg25/TinyPPG --detector-results runs/matched_hr_head_20261102_135114/results/compact --min-clean-seconds 8 --output runs/tinyppg_validation_NEW_RUN
```

Additional ablation: **frozen TinyPPG -> longest accepted contiguous PPG segment -> classical pulse peaks -> HR**. This direct peak-estimator experiment is implemented in the existing watch_train.py `--mode tinyppg-peaks`; it does not fit an HR neural network. The completed pilot is `runs/tinyppg_peaks_20261102_1632/`. On the identical 98 paired windows, mean participant MAE is **11.36 BPM full-window pulse peaks versus 9.94 BPM TinyPPG-selected-crop pulse peaks**. Mean participant RMSE is 17.70 -> 17.74 BPM, so not every metric improves. P001: 15.86 -> 12.41; P002: 12.89 -> 10.62; P003: 5.32 -> 6.78 BPM. Two people improve, one worsens. Only 98/1,069 windows are accepted/estimated (9.2% pooled coverage). This is a fixed-operating-point pilot, not broad superiority, detector segmentation validation or a 15-fold public LOSO result. It retains the original 30-second ECG target for each shorter crop. Disjoint clean intervals are never joined into an invented pulse timeline. Tests: 25 passed. Choose MODE='tinyppg-peaks' in the existing notebook for this optional ablation; the primary default is MODE='benchmark' for TinyPPG -> our CNN with standalone baselines.

**LOSO distinction:** the completed HR study rotates the held-out watch test person through P001/P002/P003 (three outer folds), using complete validation sessions from the other two people. S1-S14 fitting/S15 validation is a fixed public HR-pretraining split, not public LOSO. The report's planned public protocol instead rotates the test participant through all S1-S15, selecting settings solely on the remaining subjects. The TA detector metadata names published train/validation/test arrays without participant membership or fold-specific checkpoints. Confirm with the TA which subjects were excluded from each TinyPPG checkpoint before claiming independent 15-fold public detector/framework evaluation. The current custom watch assessment uses the externally trained frozen detector. The report specifies a learned HR regressor; making peak detection the primary estimator is a method revision to agree with the TA, while existing CNN results remain comparison evidence.

Reproduce the direct TinyPPG/peaks result without HR training, reusing fingerprint-checked detector outputs from the completed benchmark:

```powershell
& 'C:/Users/user/anaconda3/python.exe' -X utf8 -m hr_research.watch_train data/prepared/watch25 --mode tinyppg-peaks --tinyppg-package data/external/tinyppg25/TinyPPG --detector-results runs/matched_hr_head_20261102_135114/results/compact --tinyppg-threshold 0.5 --min-clean-seconds 8 --output runs/tinyppg_peaks_NEW_RUN
```

Omit `--detector-results` to run the frozen detector directly on prepared watch inputs. The comparison reports ungated full peaks, TinyPPG-gated full peaks, actual clean-crop peaks, and the paired full/crop comparison where both return an estimate. Config records data, detector and code fingerprints; predictions retain sessions, crop boundaries and abstentions. No acceptance thresholds are selected from the test scores.

## Current training session

The latest development experiment **completed at 2026-11-02 15:03:49 KST**, after starting at 13:51:29 (about 1 hour 12 minutes), in `runs/matched_hr_head_20261102_135114/`. The process is no longer running and errors.log is empty. It tested one change: **head-only watch fine-tuning as an alternative to full-model fine-tuning**. Validation selected strategy and learning rate separately for each fold/input path. Both compact and CorNET received the same six candidates: full/head at 0.0001, 0.0003 and 0.001, maximum 40 epochs per trial, patience six. In the head-only arm encoder weights and BatchNorm running statistics stayed frozen; encoder dropout stayed disabled. Public pretraining fitted the full model. This is the standard frozen-feature transfer option described in the [PyTorch transfer-learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).

The full-window paths selected full fine-tuning in every fold, preserving mean participant MAE **11.39 BPM compact / 10.41 BPM adapted CorNET** across 1,069 windows. Crop validation improved, but crop test MAE worsened from **10.80 to 11.16 BPM compact**, and **10.33 to 10.63 BPM CorNET**, on the same 98 accepted windows. The new strategy did not establish improved generalization. On that accepted subset the separately trained full-window models score 7.08/6.18 BPM. In the same-checkpoint input ablation compact scores 11.78 BPM on full inputs versus 11.16 on crops; CorNET is 10.63 for either input to two decimals. Report that limited paired result separately from the stronger full-window control and 9.2% pooled acceptance. Latest selected learning curves are in `results/learning_curves.png`.

The run reuses each architecture's verified public raw/crop checkpoints from `runs/matched_hr_20261102_093803/results/`, retaining S1-S14 training and S15 validation. Reuse checks public cache fingerprints, detector, model source, sample rate, recipe and checkpoint provenance/hashes. It repeats watch fitting with the expanded strategy search; public weights are referenced, not copied or trained again. New `pretraining/summary.json` files record their source paths. TinyPPG, signal preprocessing, ECG targets, participant/session splits and acceptance settings stay fixed. Tests passed: **23**, including exact encoder/buffer preservation, matched strategy budgets and rejection of incompatible reused pretraining. Current test people were previously inspected; future confirmation needs untouched participants/recordings.

`training.log` contains every epoch and the strategy/LR. `errors.log` captures failures; `job.json` records the launch. Completed results are under `results/compact/` and `results/cornet/`; `results/comparison.csv` and `results/comparison.json` compare matching cohorts. The previous matched experiment finished at **12:44:54 KST**, after about **3 hours 4 minutes**, with full-window mean participant MAE 11.39 BPM for compact and 10.41 BPM for adapted CorNET. It remains the reference. The earlier compact-only transfer run remains in `runs/hr_transfer_20261102_043351/`.

**TinyPPG is already trained and stays frozen. Our HR estimator is trained.** No new artifact labels are needed merely to train HR: ECG-derived BPM provides the HR target. Reviewed clean/artifact masks are needed to measure detector segmentation accuracy, which is a separate task. The earlier focus on retraining the detector blocked a valid transfer-training path unnecessarily.

The current design uses public data and watch data in two stages, all at 25 Hz:

1. **Public HR pretraining:** PPG-DaLiA S1-S14 provide 8,084 fitting windows; S15 provides 528 validation windows. Train one full-window HR control and one accepted-crop HR model using the frozen TA detector. Maximum 60 epochs, AdamW LR 0.001, batch 64, patience eight. Save each best validation checkpoint. There is no claimed public test score: the detector was trained using public arrays, so its overlap with public participants cannot establish independent public evaluation.
2. **Watch fine-tuning/evaluation:** initialize each HR path from its corresponding public checkpoint. Fit on two watch people's non-validation sessions, select using their held-out validation sessions, and test the third person. Repeat three folds. Public pretraining sees no watch recordings. Validation people overlap watch training people; each watch test person stays excluded from HR fitting/selection. This gives a participant-held-out watch transfer study rather than mixing overlapping windows randomly across train/test.

The local data contain 9 unique sessions from 3 people and 1,069 candidate windows; Mekan-session1 is a duplicate and remains excluded. The public 25 Hz cache contains 15 people and 8,612 windows. Original recordings, previous runs and received weights are preserved.

## Baseline comparison and next experiment

The completed HR CNN already beats the implemented classical comparators. All figures below are unweighted means of the three participant MAEs, not pooled-window MAE:

| Fair comparison cohort | Our full-window CNN MAE | Comparator MAE |
| --- | ---: | ---: |
| All eligible windows (100% coverage for both) | 11.39 BPM | Spectral: 22.21 BPM |
| Windows where pulse peaks produced an estimate | 10.79 BPM | Pulse peaks: 21.91 BPM |
| All eligible windows, completed matched neural comparison | 11.39 BPM | Adapted CorNET: 10.41 BPM |

Classical PPG pulse-peak detection is already implemented and evaluated, without training. It uses the same filtered/normalized PPG, finds positive peaks with prominence 15% of window range, enforces a 40-220 BPM interval range, and returns 60 / mean(inter-peak intervals) when at least three eligible intervals exist. ECG supplies only the evaluation target. The algorithm produced estimates for 986/1,069 windows (92.2% coverage); the other 83 are explicit abstentions. On exactly those same 986 windows, mean participant MAE is **10.79 BPM compact, 10.03 BPM adapted CorNET, 21.91 BPM pulse peaks, 22.39 BPM spectral**. The `peak_available` rows in the latest comparison.csv contain participant MAE/RMSE/bias and coverage. See `runs/matched_hr_head_20261102_135114/results/baseline_comparison.png` for the matched comparison plot. The 11.39/10.41/22.21 scores above use all 1,069 windows, so keep their cohort separate from the peak-available comparison.

This is not yet a claim of beating a published neural model. The existing runner now supports an attributed CorNET architecture reimplementation: two Conv1D stages (32 filters, kernel 40, BN/ReLU, max-pool four, dropout 0.1), two 128-unit LSTMs and a scalar HR head. The original architecture targets 125 Hz/eight-second inputs. Our CorNET adapter linearly interpolates each unpadded 25 Hz window/crop to 125 Hz internally, preserving kernel timing without recovering lost bandwidth. The common 30-second windows/crops, bandpass/MinMax, loss, optimizer, pretraining and selection replace the original training recipe. Padding is excluded from normalization/pooling and the last valid unidirectional LSTM output is selected. PyTorch LSTM initialization/two-bias parameterization and BN epsilon/update settings are recorded in config.json. This is an adapted architecture comparison, not reproduction of the original paper's numerical scores or author code/weights.

In the first matched run the TinyPPG + crop-trained compact CNN scored 10.80 versus 7.08 BPM for the separately trained full-window CNN on the same accepted subset. The latest strategy-selection run scores 11.16 versus 7.08 BPM. Latest CorNET crop/full-control scores on that same subset are 10.63/6.18 BPM, with only 98/1,069 windows accepted overall. The paper's separate fixed-checkpoint comparison remains available in each architecture's result table; do not conflate these two controls.

Increasing epochs alone is not the next justified change. In the completed matched run the selected crop models reached their best validation epochs at 1-2 for both architectures, then worsened while training loss decreased. The next run therefore tests preserving pretrained features while adapting only the regression head, alongside the full-fine-tuning control. Validation chooses the saved strategy/LR/checkpoint. No improvement in held-out error is guaranteed. Acceptance calibration remains separate validation work; keep a record of each hypothesis and choose further changes using validation, not test MAE.

The compact model is practical locally: its earlier full transfer run took about 10.3 minutes on CPU. CorNET has 257,601 parameters versus compact's 33,233. The completed matched experiment took about three hours with early stopping. Reusing public checkpoints avoids repeating that stage; the new six-candidate watch search can still take hours. The existing notebook supports either architecture or both and optional checkpoint reuse; GPU availability does not guarantee better accuracy.

Baseline sources: [CorNET, Biswas et al.](https://imec-publications.be/entities/publication/5b3760f7-6a36-495a-9c0c-6ef69b861da1), architecture cross-check in [Rocha's research thesis, Figure 6.4](https://fileserver-az.core.ac.uk/download/348667828.pdf). Implementation and adaptations are recorded by architecture_metadata() in model.py.

## Which code trains the model?

| File | Purpose |
| --- | --- |
| [watch_train.py](hr_research/watch_train.py) | Current entry point: public pretraining, watch fine-tuning, subject/session splits, evaluation |
| [training.py](hr_research/training.py) | Actual HR optimization in fit_hr, batches, validation, early stopping, checkpoints |
| [model.py](hr_research/model.py) | Compact HR CNN, attributed CorNET architecture/adapter, shared loss, pulse-peak and spectral comparators |
| [artifact.py](hr_research/artifact.py) | Frozen TA detector, aligned probabilities/crops; separate public detector fitting/calibration helpers |
| [custom_data.py](hr_research/custom_data.py) | Raw watch/ECG preparation and candidate reference targets |
| [data.py](hr_research/data.py) | Shared preprocessing and public cache contracts |
| [run.py](hr_research/run.py) | Original native64 public LOSO experiment, separate from this transfer run |
| [test_pipeline.py](hr_research/test_pipeline.py) | Subject separation, initialization, frozen detector, output alignment and training tests |

The CNN has four Conv1d/ReLU stages (16, 32, 48, 64 channels), masked average pooling and a small regression head producing one BPM value. Each training update predicts BPM from PPG, compares it against the ECG-derived BPM with scaled Smooth-L1 loss, backpropagates that error and updates only HR weights using AdamW:

```python
optimizer.zero_grad(set_to_none=True)
loss = model.training_loss(x.to(device), y.to(device), lengths.to(device))
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
optimizer.step()
```

TinyPPG parameters do not receive gradients. ECG is the target/reference, not an inference input. IMU and activity names are not HR inputs. One epoch is one pass through the fitting examples. Validation does not update weights; it selects the saved checkpoint and early stopping.

For a quick saved-model demonstration, run this in Python from the project root. It performs inference without retraining and reproduces compact's P003 held-out fold: 237 windows, MAE about 7.73 BPM (not the three-person mean of 11.39 BPM).

```python
from pathlib import Path
import torch
from hr_research.watch_train import load_prepared
from hr_research.training import load_hr_checkpoint, predict, metrics
torch.set_num_threads(2)
root = Path('runs/matched_hr_head_20261102_135114/results')
record = load_prepared(Path('data/prepared/watch25'))['P003']
model = load_hr_checkpoint(root / 'compact/subject_P003/raw/hr_best.pt', 25, torch.device('cpu'))
estimates = predict(model, record['x'], 32, torch.device('cpu'))
print(metrics(record['y'], estimates))
```

## Preprocessing and accepted signal

Both sources use 25 Hz, 30-second/750-sample PPG windows, 15-second stride, 0.9-5 Hz Butterworth filtering (SciPy butter N=3 plus sosfiltfilt) and Min-Max per window. The public stream is resample_poly-downsampled from 64 Hz before windowing. Watch timestamps are regularized to a 40 ms grid. Already prepared inputs are never filtered a second time. Basic continuity/finite/reference gates apply; ordinary motion is not a reason to discard a whole session.

The frozen TA network returns one artifact probability per sample using its original padding/cropping wrapper. This declared development run uses the TA's artifact > 0.5 threshold and the longest contiguous clean crop of at least eight seconds. The crop retains the original 30-second ECG target; this is a limitation during rapidly changing HR. Threshold/minimum-duration calibration on watch validation remains method work and is not falsely claimed complete.

## Watch split and settings

| Watch test person | Watch fitting windows | Watch validation windows | Watch test windows |
| --- | ---: | ---: | ---: |
| P001 / Mekan | 474 | 237 | 358 |
| P002 / Danny | 358 | 237 | 474 |
| P003 / Ibod | 594 | 238 | 237 |

Validation sessions: P001=Mekan-session4, P002=Danny-session4, P003=Ibod-session2. Complete sessions are separated before batching. Watch optimization uses maximum 40 epochs, batch 32, patience six, weight decay 0.0001 and seed 42. The completed matched experiment compared three LRs (0.0001, 0.0003, 0.001) with full fine-tuning. The new experiment compares those same LRs under full and head-only fine-tuning, equally for both architectures. Public initializations were fitted without watch data. Validation chooses strategy, LR and epoch; test scores never choose them.

## Starting another run or using Colab

The existing four-cell [Colab notebook](notebooks/Train_HR_Colab.ipynb) launches the same source. Upload hr_research/, pyproject.toml, data/cache25/, data/prepared/watch25/ and data/external/tinyppg25/TinyPPG/ to matching paths under MyDrive/GradResearch/. Change the TRAINING SETTINGS cell, then Run all. It prints each epoch and displays a selected HR learning curve in the final cell. No new script, copied code ZIP or separate notebook is needed.

Local equivalent (choose a new output path):

```powershell
& 'C:/Users/user/anaconda3/python.exe' -X utf8 -u -m hr_research.watch_train data/prepared/watch25 --mode benchmark --architecture both --fine-tune-strategies full head --reuse-pretraining runs/matched_hr_20261102_093803/results --public-cache data/cache25 --tinyppg-package data/external/tinyppg25/TinyPPG --public-validation-subject S15 --pretrain-epochs 60 --pretrain-lr 0.001 --pretrain-batch-size 64 --pretrain-patience 8 --validation-session P001=Mekan-session4 --validation-session P002=Danny-session4 --validation-session P003=Ibod-session2 --lr-candidates 0.0001 0.0003 0.001 --epochs 40 --batch-size 32 --patience 6 --keep-awake --output runs/matched_hr_head_NEW_RUN
```

Current background training logs are in the launched job folder, not a Colab runtime. `--keep-awake` requests a temporary Windows idle-sleep block only during this process and clears it afterward; it does not override shutdown or explicit sleep. Keep the PC powered on and plugged in. No permanent power plan is changed.

## Epochs, curves and saved weights

Open training.log to follow PUBLIC HR PRETRAINING and WATCH HR TRAINING stages. HR lines show epoch/max, training loss and validation MAE in BPM. Public pretraining histories are saved after every epoch; selected watch histories and every LR trial history are saved with their models. Each model keeps one selected checkpoint; losing checkpoint copies are not retained.

Under the current session's results/ directory:

- `pretraining/raw/hr_best.pt`, `pretraining/combined/hr_best.pt`: public HR initializations, each with hr_history.json.
- `pretraining/summary.json`: the public training/validation split and validation-only metrics, not a public test claim.
- `subject_Pxxx/raw/hr_best.pt`, `subject_Pxxx/combined/hr_best.pt`: fine-tuned HR models for the fold testing that person; hr_history.json and selection.json record progress/selection.
- `predictions.csv`, `metrics.json`, `detector_predictions.npz` within each fold: test estimates, targets, abstentions and crop locations.
- Root `config.json`, `summary.json`, `results_by_person.csv`, `overall_summary.csv`: reproducible settings/fingerprints and held-out-person results.

The notebook's final cell reads HISTORY_TO_VIEW, for example pretraining/combined/hr_history.json or subject_P001/combined/hr_history.json. For the matched run prefix these paths with compact/ or cornet/. It plots training loss and validation MAE separately and displays comparison.csv once both architectures finish. Set OUTPUT to a saved run and rerun only the plotting cell to inspect it without training again. A decreasing training loss with rising validation MAE can indicate overfitting; the best validation checkpoint is what is kept.

## Inspect the actual filtered data

Open [filtered_data_review.html](runs/hr_transfer_20261102_043351/results/filtered_data_review.html) in a browser. Select watch/public source, session and window, then zoom into any panel. It contains 71 representative windows covering the prepared sessions, with raw PPG, bandpassed PPG, exact saved normalized input, predicted artifact probabilities, and raw ECG/candidate peaks. [filtered_data_examples.png](runs/hr_transfer_20261102_043351/results/filtered_data_examples.png) is a compact before/after example.

The review replayed preprocessing for all 9,681 prepared windows (8,612 public plus 1,069 watch) directly from the original sources and obtained exact normalized-input agreement, no nonfinite/flat prepared windows, and no target-algorithm reproduction mismatches. This checks numerical consistency, not the physiological correctness of ECG beats or synchronization. Repeated high-amplitude ECG plateaus were flagged in Mekan-session3, Mekan-session4 and Danny-session4; inspect those reference intervals before treating the current scores as final. The heuristic is a review flag, not confirmed clipping or an automatic exclusion. No original samples, labels, timestamps or trained models were changed.

## Interpretation and paper alignment

This run follows the core staged design: pretrained/frozen detector, PPG-only HR fitting, participant separation, validation-based HR selection, and identical-checkpoint full-versus-crop evaluation on the same accepted test windows. Pulse-peak and spectral comparators are included; the matched experiment adds the attributed CorNET HR architecture. Report it as an adapted common-protocol comparison.

It is a **public-pretrained/watch-tested transfer experiment**, authorized by the user's request to use the 15 public people along with the custom data. It is not the original native64 15-fold public detector/HR experiment described in the midterm paper. Update Methods to describe this transfer design before claiming it as the final paper experiment. Detector threshold/minimum-duration calibration, ECG peak/timing review, and segmentation validation on watch recordings remain open. Those are not reasons to pretend the HR model cannot be trained tonight.

Report coverage beside MAE/RMSE. Same-checkpoint control is combined_full_on_accepted versus combined. The separately fine-tuned full-window control is raw_on_accepted on that same subset. Null estimates/zero coverage are explicit abstentions, not zero error. Avoid tuning on the current test results; use new untouched data to confirm later design changes. The previous watch-only run accepted just 98/1069 windows (9.2%), so any gain must be interpreted with its coverage.

The original native64 public experiment remains available through hr_research.run and requires correctly aligned subject-provenanced artifact annotations for per-fold detector training/calibration. It is separate; it does not require changing the watch's correct 25 Hz rate. Source report: data/research_docs/midterm_grad_research_report_mekan (1).docx. The authorized collection protocol was shortened from its original 45 minutes to 30 minutes and must be documented as a revision.

## Repository layout and history

There is one README and one thin notebook. Actual sources are in hr_research/, the working collector in The-app/, raw recordings in data/raw/, one active watch dataset in data/prepared/watch25/, and the TA bundle in data/external/tinyppg25/TinyPPG/. Data, weights and results are ignored by Git. Shared Android protocol-ui Java source is actual app code and remains.

Redundant handoffs/old guides/smoke outputs and historical candidate copies were moved outside this repo to the sibling Grad Research Archive/20261102-repo-cleanup/. Its before/ source matches the preserved historical run hashes; moves.json maps relocated paths. Existing recordings, past model weights, scores and plots remain unchanged. No new helper script or guide has been added.

Sources: [PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg), [TinyPPG paper](https://arxiv.org/abs/2305.03308), [author code](https://github.com/SZTU-wearable/Tiny-PPG), [Windows execution-state API](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-setthreadexecutionstate).
