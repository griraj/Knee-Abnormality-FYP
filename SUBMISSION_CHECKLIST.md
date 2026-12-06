# M3 submission checklist

## Completed implementation and saved execution evidence

- [x] Dataset/label coverage audit and honest scope mapping; missing labels remain unknown.
- [x] Pretrained ResNet18 and a matched CNN baseline; completed training and OOF evaluation.
- [x] Class-wise results and paired uncertainty estimates; no unsupported superiority claim.
- [x] Mean/max/gated-attention fusion ablation; negative attention result documented. (Slice pooling within each plane only.)
- [x] Plane-level fusion ablation (slide 17: late / feature / attention). Completed on Kaggle GPU and saved as Version 18 with outputs: 27 checkpoint replays and output checks passed; concat reproduces Version 10 within 3e-8. Neither late fusion nor cross-plane attention establishes an improvement; concat retained. Results in `REPORT_NOTES.md`.
- [x] Source-linked contextual research comparison with target-compatibility notes.
- [x] Held-out Grad-CAM, missing-plane experiments and GPU efficiency benchmarking.
- [x] Three-case integrated demonstration with actual inference and browser checks, saved in Version 15.
- [x] Portable post-training notebooks include explicit output verification cells.
- [x] Rerun guide, report notes, curated code archive and hash manifest prepared locally.

## Final submission actions and scientific limits

- [x] Consolidated release audit passed on Kaggle on 29 November 2026 against the saved Version 15 outputs. The receipt verifies saved records and integrity; it is separate from historical model execution checks.
- [x] **MRNet-style baseline (slide 17, M2).** Code, notebook and six unit tests ready in `mrnet_baseline.*`; the GPU run was skipped for FYP-1 and is the first FYP-2 evaluation task (report Sections 5.4 and 7.6).
- [x] Final report written: `report/FYP1-FinalReport.tex` (with `diagrams.tex`, `references.bib`, `figures/`); built PDF `report/FYP1-FinalReport-F26-187-KneeMRI-AI.pdf`. Rebuild with XeLaTeX (Times New Roman and Arial fonts required).
- [ ] Check the actual M3 marking rubric and supervisor expectations; this checklist is not a substitute for them.

## FYP-1 Final requirements (handbook Forms 4, 5, 10, 13 and committee announcements)

- [ ] **CI/CD:** put the code in the group's GitHub repository with each member committing their own work; `.github/workflows/tests.yml` runs syntax checks, the 25 unit tests and the manifest hash check on every push. The panel may use commit history to judge individual contribution.
- [ ] **Form 13 (tool/GenAI disclosure):** report Appendix B. Complete the red OpenAI Codex and ChatGPT rows (which modules, category, what the group changed, how outputs were checked), rebuild the PDF and sign. Missing disclosure scores the responsible-tool item 0.
- [x] **Form 10 (panel action register):** report Appendix A, actions A1-A5. The panel-status column is completed by the panel.
- [x] **Full final report** in handbook format (Times New Roman 11, Arial headings, margins T 1.5" / B 1" / L 2" / R 1", 1.5 spacing, roman preface numbering, handbook chapter order).
- [x] **File name:** `FYP1-FinalReport-F26-187-KneeMRI-AI.pdf`.
- [x] **Presentation (5-7 min):** `report/FYP1-FinalPresentation-F26-187-KneeMRI-AI.pptx`, 12 slides with speaker notes. Still to do: record the backup demo video and rehearse to time.
- [ ] **Live demo:** Form 4 caps demo marks for demo-only or hardcoded behaviour. The current demo replays three cached cases; prepare to run fresh inference on held-out studies live, or explain the replay's verified checkpoint inference.
- [ ] Reconcile the FYP's proposed secondary-target scope with the available RSNA labels with the supervisor. Dataset access/acquisition is paused; this scientific limitation is unresolved.
- [ ] If M3 requires arbitrary uploaded DICOM studies or a deployed application, implement and test that separately. The current demo uses three cached held-out studies.
- [ ] If complete clean-room retraining is required, rerun all training stages with the original private inputs and recorded protocol; replaying saved evidence alone does not prove that.

Only 58 studies have expert labels. Weak labels are not expert ground truth. Attention fusion did not improve on mean pooling. Patient independence, external generalization and clinical usefulness remain unverified. These are report limitations, not software bugs that an audit can remove.
