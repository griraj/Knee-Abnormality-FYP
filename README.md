# Module 1 M3 reproducibility guide

This folder contains the runnable extensions for the completed Module 1 experiments and demonstration. The executed evidence is in the private [Module 1 Kaggle notebook](https://www.kaggle.com/code/griraj/module-1), through Version 18 (the version cited in the report); an executed copy of the latest saved version (Version 19) is in [evidence/](./evidence/). Portable notebooks contain source and verified result summaries; they are not substitutes for the executed notebook outputs.

## Project scope

The FYP concerns difficult secondary knee MRI abnormalities. The current RSNA implementation evaluates these 12 available labels: ACL, MCL, Medial Meniscus, Lateral Meniscus, Medial OA, Lateral OA, PF OA, Effusion, Synovitis, Baker's, Contusion and Fracture.

Only 58 studies have expert labels. The 4,349 other studies supplied report-derived weak labels, not new expert ground truth. Unsupported proposal targets include PCL, LCL, IFP and plica. Synovitis is not plica; OA is not an equivalent cartilage-defect target; Baker's cyst does not cover every cyst. Further dataset acquisition is paused at the user's request.

## Which files to use

- [expanded_training.ipynb](./expanded_training.ipynb): matched CNN and frozen pretrained ResNet18 training on expert plus gated weak labels; final class-wise results and paired uncertainty audit.
- [fusion_and_research.ipynb](./fusion_and_research.ipynb): matched mean, max and gated-attention ablation; contextual comparison with MRNet, CoPAS, KAMRNet and gated MIL.
- [plane_fusion.ipynb](./plane_fusion.ipynb): completed and saved in Kaggle Version 18. Plane-level fusion ablation completing the slide-17 M3 plan (feature-level concat vs late fusion vs cross-plane attention), with all seven missing-plane masks per strategy. Source: [plane_fusion.py](./plane_fusion.py); local tests: `test_plane_fusion`.
- [mrnet_baseline.ipynb](./mrnet_baseline.ipynb): **completed** in the private Kaggle notebook [m3-mrnet-baseline](https://www.kaggle.com/code/griraj/m3-mrnet-baseline), Version 4 (Tesla T4, about 90 minutes after setup; output audit PASS). MRNet-style baseline (per-plane fine-tuned AlexNet, max over slices, logistic plane combination) on the project's folds and schedules; closes the slide-17 M2 baseline item as an architectural re-implementation. Includes the setup cell. Aggregate results are copied to [evidence/mrnet_baseline_v4/](./evidence/mrnet_baseline_v4/). Source: [mrnet_baseline.py](./mrnet_baseline.py); local tests: `test_mrnet_baseline`.
- [report/FYP1-FinalReport.tex](./report/FYP1-FinalReport.tex), [report/diagrams.tex](./report/diagrams.tex) and [report/references.bib](./report/references.bib): final report LaTeX sources; the final PDF, presentation and poster are in [1_Report](../1_Report/) of the submission package.
- [gradcam.ipynb](./gradcam.ipynb): regenerate 36 target-specific attribution grids on three held-out cases, with image-path checkpoint checks.
- [missing_planes.ipynb](./missing_planes.ipynb): evaluate seven plane-availability scenarios over 58 expert studies and three seeds.
- [efficiency.ipynb](./efficiency.ipynb): matched CNN/ResNet18 inference latency, model size, parameter count and GPU allocator memory measurements.
- [integrated_demo.ipynb](./integrated_demo.ipynb): replay the held-out pipeline and export the interactive three-case demonstration.
- [verify_outputs.py](./verify_outputs.py): standalone output integrity checks. These checks are now included as the final cell of each post-training notebook.
- [release_audit.py](./release_audit.py): verify and consolidate saved execution evidence without retraining.
- [REPORT_NOTES.md](./REPORT_NOTES.md): results and interpretation for incorporation into the university report.

The unprefixed original pipeline scripts and the older downloaded Module 1 notebook are historical material and are excluded from this code archive. That downloaded notebook predates the later M3 extensions. Older extension narratives describe their stage at the time; use this guide and the latest saved outputs for current status. The earlier combined Grad-CAM/missing-plane notebook is superseded by the separate notebooks above.

## Required private inputs

1. The original RSNA Knee Abnormality Detection competition input, with its access terms accepted on Kaggle. Training/cache reconstruction needs the actual MRI files; the post-training checks do not need to scan the full competition tree.
2. The [private Version 11 artifact snapshot](https://www.kaggle.com/datasets/griraj/module-1-m3-version-11-private-artifacts). It preserves the expert cache, manifests, folds, weak-label manifests, full CNN/ResNet18 checkpoints, fusion heads and shared frozen encoder.
3. Module 1 **Version 15 output** as a notebook input when resuming a fresh runtime. It contains the Grad-CAM, missing-plane, efficiency and integrated-demo outputs. Check that `m3_integrated_demo/completion.json` is present; an older attached output version is insufficient.

Input mount paths can have several directory levels. The standalone post-training scripts search bounded paths under `/kaggle/input`; they do not recursively enumerate all MRI files. Do not move studies between folds or regenerate labels with different defaults to bypass missing files.

## Fast verification and demonstration

1. Open a fresh Kaggle notebook or append a portable extension to Module 1. Attach the inputs listed above. Do not use Run All on the long historical notebook just to display the demo.
2. Run [release_audit.py](./release_audit.py) to consolidate saved evidence. This audit verifies records and hashes; it does not rerun every training experiment.
3. For fresh inference on the three demonstration cases, run [integrated_demo.ipynb](./integrated_demo.ipynb). The generator loads each case's held-out fold checkpoint and checks all seven plane combinations against saved predictions. It also checks the 36 attribution scores.
4. Test case and target selectors, plane removal, all-absent rejection, reset and score export. Full-plane heatmaps must be hidden when a plane is missing. The browser interface replays verified predictions; it does not execute PyTorch in JavaScript.
5. Download `/kaggle/working/m3_integrated_demo/index.html` and open it in a browser for an offline presentation. The HTML embeds the three cases and all target maps; it is not a general DICOM-upload application.
6. Save a new Kaggle Quick Save **with output files**, and verify its Successful status. Preserve the four completed post-training output folders.

## Rerunning individual post-training experiments

Run the corresponding portable notebook above and its final verification cell. Grad-CAM and missing-plane testing use the Version 11 mean-pooling model. Efficiency uses the Version 10 expanded-comparison CNN and frozen ResNet18 checkpoints; its model family has the same input convention but should not be confused with a timing run of the later attention model.

Grad-CAM: three first-held-out cases, one per fold, all 12 targets, final ResNet18 residual activations and pre-sigmoid logit gradients. Coarse attribution is not segmentation or validated lesion localization.

Missing planes: fixed saved models, zero the missing plane's pooled feature vector, no rescaling or retraining. Seven nonempty masks, all three seeds and all 58 expert OOF studies. Conditional intervals are exploratory. The bootstrap may take several minutes; this is not a training run.

Efficiency: a CUDA GPU is required. Both arms use FP32, evaluation/inference mode, identical uint8 `[N,3,8,224,224]` inputs, RGB normalization and slice chunks of 16. Batch sizes 1 and 4, three alternating-order rounds, ten warm-ups and 30 timed iterations per round produce 360 measurements. CUDA is synchronized around host-clock timings. Report the actual GPU and environment from the output, not the local Windows interpreter. Results cover GPU-resident preprocessing plus encoding/fusion/classification/sigmoid; they exclude disk access, DICOM decoding and host transfers. Allocated/reserved memory is the PyTorch process allocator, not whole-device VRAM.

## Reproducing training rather than replaying saved evidence

This requires the original competition MRI files and substantially more compute. The intended order is:

1. Module 1 preparation: label audit, versioned 58-study expert cache, UID-aligned manifest and three-fold split.
2. [comparison_and_label_expansion.ipynb](./comparison_and_label_expansion.ipynb): expert-only controlled comparison and local report-label extraction/gating. Read its prerequisites; this is historical Version 7–9 work, not the expanded final comparison.
3. [expanded_training.ipynb](./expanded_training.ipynb): rebuild the temporary expanded image cache from the unchanged private manifests, then train paired CNN and frozen ResNet18 arms. Do not substitute unknown labels with zeros. Pixel-validated weak training pools were 4,028/3,908/4,050 by fold after decoding exclusions.
4. [fusion_and_research.ipynb](./fusion_and_research.ipynb): run with the same temporary cache and definitions from expanded training, then execute its research/result audit.
4b. [plane_fusion.ipynb](./plane_fusion.ipynb) (completed in Version 18): in a fresh GPU session, first run [plane_fusion_kaggle_setup.py](./plane_fusion_kaggle_setup.py) to restore the private Version 11 artifacts and rebuild the temporary features; otherwise run in the same session (it needs `/tmp/m3_expanded_cache/pretrained_features.npy` once, then saves `m3_plane_fusion/plane_features_PRIVATE.npz` for later sessions). It reuses the exact Version 10 features, sample schedules and initial heads, so its concat arm should reproduce the Version 10 frozen ResNet18 predictions exactly. The Version 11 slice-fusion mean model re-encoded slice features separately (agreement < 5e-5) and is expected to differ slightly.
5. Run the post-training notebooks and their output checks in the order Grad-CAM, missing planes, efficiency, integrated demo. A fresh runtime must restore prior output receipts and folders as required by each stage.

The paired training protocol uses three seeds (42, 43, 44), three held-out expert folds, four fixed epochs, batch size four with two expert and two weak samples drawn with replacement, AdamW learning rate 0.001 and weight decay 0.0001, masked label loss, source weights 1.0 and 0.25, and a preselected final epoch. Class weighting and weak-label gate decisions use training experts only. All 58 expert studies are excluded from the weak pool. Training/checkpoint metadata preserve frame, protocol and sample-schedule hashes. Frozen ResNet18 trains only its head; the compact CNN trains end to end.

Reproducibility of saved predictions has been checked. A complete clean-room retraining of every stage from this release package has **not** been performed. The original single-GPU runtime, private artifact snapshot and dependencies remain part of the experiment's provenance. Never claim a newly rerun experiment merely because its saved-output audit passes.

## Environment and tests

The verified efficiency run used Tesla T4, Python 3.13.15, PyTorch 2.11.0+cu128, CUDA 12.8 and cuDNN 91900. These are recorded observed values, not a fully resolved environment lock. Do not force those GPU packages into the local Windows Python 3.14 environment. The release audit records installed distribution versions from the actual Kaggle runtime.

Focused local tests cover label masking/gating, cohort construction and deterministic expert/weak sampling:

```text
python -m unittest test_report_labels test_expanded_dataset test_expanded_comparison test_plane_fusion test_mrnet_baseline
```

They do not replace GPU model, image decoding, checkpoint replay or browser checks. This cleaned share folder omits the local virtual environment, generated caches, temporary build files, duplicate submission folder and downloaded MRI cache. MRI data and trained checkpoints remain in the private Kaggle inputs/outputs described above. Group members need access to those private inputs to execute the experiments.

The redundant standalone code ZIP was removed; the versioned code package is still embedded in the self-contained release notebook and saved in Kaggle Version 16 outputs. The root SHA-256 source manifest identifies the retained curated code files. Reports, poster, slides, original pipeline sources and historical notebook are retained for project context. Keep private outputs and any dataset-derived demo under the source dataset's terms; sharing code does not grant data redistribution rights.
