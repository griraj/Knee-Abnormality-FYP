# Module 1 report notes

These notes summarize the completed exploratory experiments recorded in Module 1 through Version 18 (plane-level fusion added in Version 18) and the MRNet-style baseline in notebook `m3-mrnet-baseline` Version 4. The final report (`1_Report/FYP1-FinalReport-F26-187-KneeMRI-AI.pdf` in the submission package) presents the same results in full.

## Dataset and target limitations

The RSNA cohort contains 4,407 studies, but only 58 have complete expert labels for the 12 evaluated targets. The remaining 4,349 studies supply reports for weak-label extraction. Unmentioned, ambiguous and uncertain findings remain unknown, not negative. Per-fold gates are fitted using training experts only; held-out experts are not used to set these gates. Weak labels expand training signals but do not increase the expert evaluation cohort or create annotations for unsupported proposal targets.

Three study-disjoint folds contain 20, 19 and 19 expert studies. Patient identity mapping is unverified, so do not call these patient-disjoint folds. Results are exploratory; external and clinical validation remain absent. PCL, LCL, IFP and plica detection are not demonstrated. Synovitis, OA and Baker's labels cannot be presented as equivalent replacements for different proposed abnormalities.

## CNN and pretrained ResNet18 comparison

The expanded experiment compares two complete learning systems on matched MRI inputs, folds, seeds, batches and losses: an end-to-end compact CNN and an ImageNet-pretrained frozen ResNet18 encoder with a trainable classifier. Each study contains eight slices per plane at 224 pixels across sagittal, coronal and axial planes. Report labels are weak training supervision, and final evaluation uses expert studies only.

Across three seeds, mean expert OOF macro AUROC was **0.500761 for CNN** and **0.568025 for ResNet18**. Mean average precision was **0.377476** and **0.434870**. The primary seed-42 paired AUROC difference was **0.059181**, with conditional 95% interval **[-0.025975, 0.135928]**. The interval includes zero; a reliable performance advantage is not established. This comparison does not isolate pretraining as the sole cause of a score difference. Expanded-versus-expert-only runs also differ in update budget and are not a data-only ablation.

Use the expanded comparison's classwise CSVs for all 12 target results and its paired interval CSV for uncertainty. Do not substitute a historical unmatched CNN score or use the standard deviation across three seeds as a confidence interval over patients.

## Multi-slice fusion ablation

Matched mean, max and learned gated-attention pooling were evaluated with the same frozen ResNet18 features and controlled training schedules. Mean macro AUROC across seeds was **0.567349 for mean pooling**, **0.548287 for gated attention**, and **0.522770 for max pooling**. Mean average precision was **0.436897**, **0.416166**, and **0.408074**, respectively.

The primary attention-minus-mean AUROC contrast was **-0.011280**, conditional 95% interval **[-0.056300, 0.040553]**. Attention did not improve the observed performance; mean pooling was retained. This is a negative ablation result, not evidence that attention cannot help other tasks or larger datasets. The fusion run's mean-pooling model is distinct from the preceding expanded comparison run; do not interchange their reported scores.

## Plane-level fusion ablation

The GPU Kaggle run completed all 27 models (three modes, three seeds, three folds), seven missing-plane scenarios and image-path checkpoint replays. The updated verification reproduced the Version 10 frozen ResNet18 control for every seed, with maximum probability difference below 3e-8. Version 11 used separately re-encoded slice features and is informational context, not the exact replication reference. The within-experiment comparisons share the same features.

Mean macro AUROC across seeds was **0.568025 for concat**, **0.578585 for late fusion**, and **0.556259 for cross-plane attention**. Mean average precision was **0.434870**, **0.446143**, and **0.429585**. Late fusion averages the available planes' logits, not probabilities; it is inspired by MRNet rather than reproducing MRNet.

For primary seed 42, late-minus-concat AUROC was **-0.001120**, conditional 95% interval **[-0.045672, 0.042546]**. Cross-plane attention-minus-concat was **-0.021218**, interval **[-0.050048, 0.006426]**. Neither contrast establishes an improvement. The seed-mean late-fusion score and the primary-seed contrast summarize different quantities. Retain concat as the simpler selected design, without claiming it is statistically superior.

The mean absolute attention gate was **0.412689**, so gates did not remain at zero; this alone does not establish useful or clinically meaningful cross-plane reasoning. Missing-plane results are saved in the scenario summary and are descriptive. All models were trained with complete planes. Only 58 expert studies support evaluation, and patient grouping remains unverified.

## MRNet-style baseline

`mrnet_baseline` re-implements the MRNet architecture (Bien et al., 2018): per-plane ImageNet AlexNet, fully fine-tuned with Adam (lr 1e-5, weight decay 0.01), spatial average then max pooling over slices, and per-target logistic regression over the three plane probabilities, fitted on outer-training experts only. It uses this project's folds, sample schedules, masked loss, four epochs and seeds. Deviations: a 12-target head per plane, eight sampled 224-px slices, no augmentation. It is not a reproduction of the published MRNet results.

The run completed in Kaggle notebook `griraj/m3-mrnet-baseline` Version 4 (Tesla T4; 3 seeds x 3 folds x 3 plane models; all nine checkpoints replayed their held-out predictions; output audit PASS). An earlier attempt was cancelled after setup and saved no fits.

Mean expert OOF macro AUROC was **0.572650** for the primary logistic combination (AP **0.454840**), **0.580470** for the mean of plane probabilities, and **0.555274 / 0.575364 / 0.547562** for sagittal, coronal and axial alone. Seed-42 paired differences: MRNet-style minus frozen ResNet18 **+0.002605**, conditional 95% interval **[-0.051855, 0.063261]**; MRNet-style minus compact CNN **+0.061786**, interval **[-0.004151, 0.126478]**. Neither establishes a difference.

Same-session efficiency on a Tesla T4 (batch one): MRNet-style median **11.06 ms** (p95 16.27 ms), 7,418,340 parameters, all trainable; frozen ResNet18 median **28.75 ms** (p95 29.02 ms), 11,275,660 parameters, 99,148 trainable. MRNet-style is faster at inference and smaller in total; the selected design trains about 75 times fewer parameters. The 28.75 ms ResNet18 timing comes from a different session than the 22.96 ms in the efficiency section; compare only same-session timings. Aggregate CSVs are in `evidence/mrnet_baseline_v4/`.

## Research comparison

The saved comparison covers MRNet, CoPAS, KAMRNet and gated attention MIL. Describe their task definitions, model choices, cohorts and validation designs, using the source-linked research comparison saved in Version 11. These are contextual comparisons, not reproductions of the published systems or a valid cross-dataset leaderboard. Only the local slice-pooling (mean/max/attention) and plane-fusion (concat/late/cross-plane attention) ablations share this project's data and protocol.

## Explanations and missing-plane evaluation

Grad-CAM generated 36 target-specific grids across three held-out cases, each showing 24 sampled MRI slices. Checkpoints reproduced held-out predictions; maps were finite, bounded and repeatable, with hook cleanup verified. These maps explain model attribution and are not expert-validated lesion localization or segmentation.

Missing-plane evaluation used fixed mean-pooling models, zero imputation of a missing plane's pooled feature vector, and no rescaling or retraining. All seven nonempty plane combinations were tested on all 58 expert studies and three seeds. Mean full-plane AUROC was **0.567349**. Removing axial, coronal or sagittal planes gave **0.558887**, **0.532775** and **0.534244**, respectively. Keeping only sagittal, coronal or axial planes gave **0.518677**, **0.549095** and **0.515449**. Conditional intervals in the saved CSVs are exploratory; they do not establish robustness to clinical missingness.

## Efficiency

On a Tesla T4, batch-one median inference latency for a preprocessed 24-slice study was **1.320412 ms for CNN** and **22.962139 ms for ResNet18**. Total parameter counts were **13,076** and **11,275,660**; trainable counts were **13,076** and **99,148**. Standardized state-dictionary file sizes were **57,654 bytes** and **45,181,635 bytes**. Peak allocated GPU memory was **40.954590 MiB** and **178.128906 MiB**. The frozen encoder still contributes parameters, memory and computation during inference.

The timing scope includes normalization, slice encoding, pooling, classification and sigmoid on GPU-resident inputs; it excludes disk loading, DICOM decoding and CPU/GPU transfers. It is not clinical end-to-end latency. The protocol produced 360 synchronized timings and 12 memory runs across batch sizes one and four, with checkpoint replay checks. Hardware, raw samples, p95 latency, throughput and allocator measurements are in the efficiency outputs.

## Demonstration and reproducibility

Version 15 integrates three held-out cases, target scores, expert labels, Grad-CAM, seven plane states and score export. All 21 case/scenario prediction replays, 36 attribution-score checks, 24 browser plane-control states and 36 actual image decodes passed. All-absent inputs are rejected, and full-plane heatmaps are hidden during missing-plane simulation.

This is an offline replay interface generated from fresh verified checkpoint inference on three cached studies. It is not an arbitrary DICOM-upload application, calibrated diagnostic service or clinical deployment. The code package supplies standalone notebooks, stage verification cells, an execution order and a SHA-256 manifest. Saved prediction reproducibility is verified; full clean-room retraining from the final package remains unperformed.

## Recommended concluding claim

Module 1 demonstrates a reproducible experimental pipeline for the available RSNA knee MRI labels, including matched model comparison, an MRNet-style baseline performing on par with the selected design, slice-level and plane-level fusion ablations (feature, late and cross-plane attention), attribution, missing-plane testing, efficiency measurements and an integrated research demonstration. The small expert cohort, unsupported secondary targets, weak-label uncertainty and lack of external validation limit the conclusions. The work does not demonstrate reliable superiority of ResNet18, attention-based slice or plane fusion, or late fusion and does not establish clinical suitability.
