# Heart rate training protocol

This protocol interprets the methods in `midterm_grad_research_report_mekan (1).docx` (Methods III.6 and evaluation paragraphs). It is a research plan, not a result. The original report remains the source for the stated aims; the decisions below make its unspecified training choices explicit before final testing.

## Research question and attribution

Train this project's own PPG-to-HR estimator and ask whether a separately attributed TinyPPG artifact stage changes its error and usable coverage. TinyPPG is an artifact segmenter, not the HR estimator. Cite Zheng et al., *Tiny-PPG* (2023), its repository, and Reiss et al., PPG-DaLiA, in the thesis and any results. The HR architecture and learned HR weights belong to this project; common CNN components alone do not establish a novel published method.

## Public-data contract

1. Use PPG-DaLiA S1–S15 with wrist BVP at native 64 Hz. Resampling to 25 Hz is a separately named transfer experiment, never silently mixed with 64 Hz.
2. For each 30-second window: 0.9–5 Hz bandpass, per-window min-max scaling, 15-second stride. Preserve the window start, subject, sample rate, and preprocessing version. The 15-second stride is an implementation choice; report it with results.
3. ECG-derived public labels describe 8-second intervals shifted by 2 seconds. Assign each 30-second window the median of finite, plausible labels whose interval centers fall in the window. Fix this aggregation before final runs. ECG is reference only, never an inference input.
4. For held-out subject Si, choose a different validation subject from the other 14 using a fixed rule; train on the remaining 13. Refit HR weights, and when applicable detector weights, for every fold. No preprocessing statistics, early stopping, threshold selection, or architecture changes can use Si.
5. Save fold configuration, seed, data eligibility counts, epoch history, checkpoint, per-window predictions, and per-subject metrics. Final public result is the mean of the 15 subject metrics, with the subject spread and number of eligible windows shown. Report MAE and RMSE in BPM, not just pooled-window error.

## Ordered experiments

**A. Sanity comparators.** Run the fixed spectral peak comparator on the same held-out windows. It is an independent comparator, not the HR model or a feature secretly fed to it.

**B. Own HR model on raw PPG.** Train the project HR model on prepared full windows from the training subjects, stop on validation MAE, and evaluate once on each held-out subject. This can proceed now. Tune architecture and training settings on training-side validation only, then freeze them for the final 15-fold run. A one-fold or capped-window run is a development check, not a thesis performance estimate.

**C. Frozen TinyPPG effect with fixed HR weights.** For each fold, train or obtain a detector whose data provenance excludes Si and calibrate its artifact threshold and minimum accepted duration on that fold's validation subject. Freeze detector and HR weights. On held-out windows, show (i) raw HR on all eligible windows, (ii) raw HR on *exactly* the accepted subset, (iii) cleaned-crop HR on that same subset, and (iv) accepted-window coverage. Only (ii) versus (iii) is the paired comparison that isolates a preprocessing change with identical estimator weights. Report rejected-window counts; do not imply that better accepted-window MAE means better performance on all windows. The 50% minimum validation coverage rule currently in code is a provisional, predeclared operating constraint and should be justified in the thesis.

**D. Crop-aware HR training (separate experiment).** Full 30-second training and short accepted-crop inference create an input-length and quality distribution shift. After artifact masks and provenance are verified, train a second HR model with a predefined mix of raw windows and *training-fold* detector crops. Choose the mix using training-side validation and rerun all folds with frozen settings. Compare its raw and cleaned predictions using the same paired method. Label this as an optimized pipeline experiment; never combine its result with B/C to claim a detector-only benefit. An accepted-only HR model is another possible ablation, but it answers a different question and has lower usable coverage.

## TinyPPG gate

The author's 64 Hz state dict is available in the historical repository, and a local 25 Hz checkpoint exists. Their subject training sets are not documented well enough here to assert PPG-DaLiA held-out independence. TinyPPG's bundled `X`/`y_seg` arrays also do not contain subject IDs. Consequently, these weights can only support exploratory tests or truly external-domain checks, never the confirmatory public LOSO artifact result. For that result, obtain sample-level masks with subject provenance, verify whether mask `1` means artifact, and train or initialize a separate detector entirely within each fold's training side. Record the author model source revision, source hash, checkpoint hash, mask provenance, and input normalization. Validate segmentation itself on train-side subjects before using its output to reject HR windows. The local 25 Hz TinyPPG configuration outputs 744 probabilities for 750 PPG samples; the adapter linearly resizes probabilities to 750 positions before crop selection. This adaptation requires visual mask-alignment checks on labeled traces.

## Own watch/Polar recordings

Keep Galaxy Watch green PPG at 25 Hz and Polar H10 ECG at its recorded rate (currently expected near 130 Hz). Audit timestamps, effective rate, gaps, overlap, activity labels, and PPG availability before building windows. Derive HR only from ECG R-R intervals, and manually review candidate R peaks/trace quality before final claims. Retain participant and session IDs. Split by participant, not window or session, when estimating generalization to new people. A session from a person in training cannot be the held-out test for that person. First report an external evaluation of the public-trained 25 Hz HR model; fine-tuning and local participant-disjoint evaluation are distinct results. Additional recordings should enter the data directory without changing the code or split rules. At least three distinct people are needed for a train/validation/test participant split in the current runner.

## Current evidence boundary

The two locally inspected July 23 pilot sessions have no watch PPG or IMU samples, so they cannot train a PPG HR estimator. Do not call their ECG-only data a completed watch training set. The public raw archive is available outside this clean branch and can be prepared. No final 15-fold HR result or valid subject-disjoint TinyPPG result has been established yet.

## Sources

- Reiss et al., [PPG-DaLiA at UCI](https://archive.ics.uci.edu/dataset/495/ppg) and [dataset readme](https://archive.ics.uci.edu/ml/machine-learning-databases/00495/readme.pdf).
- Zheng et al., [Tiny-PPG paper](https://arxiv.org/abs/2305.03308) and [author repository](https://github.com/SZTU-wearable/Tiny-PPG).
