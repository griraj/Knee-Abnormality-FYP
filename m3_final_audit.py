"""Run after comparison and report expansion. Aggregate outputs only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

comparison_dir = Path('/kaggle/working/m3_controlled_comparison')
report_dir = Path('/kaggle/working/m3_report_labels')
audit_dir = Path('/kaggle/working/m3_final_audit')
audit_dir.mkdir(exist_ok=True)
scores = pd.read_csv(comparison_dir / 'summary_by_seed.csv')
classwise = pd.read_csv(comparison_dir / 'classwise_by_seed.csv')
intervals = pd.read_csv(comparison_dir / 'paired_primary_seed_intervals.csv')
completion = json.loads((comparison_dir / 'completion.json').read_text())
assert completion['checkpoints_reloaded'] == 27 and len(scores) == 9
assert scores[['macro_auc', 'macro_ap']].notna().all().all()

source = pd.read_csv(REPORT_ROOT / 'train.csv', dtype={'StudyInstanceUID': str})
expert = source.loc[source[TARGETS].notna().all(axis=1)]
weak = pd.read_csv(report_dir / 'unlabeled_weak_labels_PRIVATE.csv', dtype={'StudyInstanceUID': str})
assert len(weak) == 4349 and not weak.StudyInstanceUID.duplicated().any()
assert set(weak.StudyInstanceUID).isdisjoint(expert.StudyInstanceUID)
assert weak[TARGETS].stack().isin([0, 1]).all()
assert weak['prompt_sha256'].nunique() == 1
assert weak['model_revision'].nunique() == 1
cohorts = pd.read_csv(report_dir / 'image_manifests' / 'expanded_cohort_summary.csv')
for fold in range(3):
    frame = pd.read_csv(report_dir / 'image_manifests' / f'fold_{fold}_image_training_manifest_PRIVATE.csv',
                        dtype={'StudyInstanceUID': str})
    held_out = set(fold_table.loc[fold_table.fold.eq(fold), 'StudyInstanceUID'])
    assert set(frame.StudyInstanceUID).isdisjoint(held_out)
    assert not frame.StudyInstanceUID.duplicated().any()
    assert frame.loc[frame.label_source.eq('report_weak'), 'loss_weight'].eq(0.25).all()
    assert frame.loc[frame.label_source.eq('expert'), 'loss_weight'].eq(1.0).all()
    assert frame[TARGETS].notna().any(axis=1).all()
    assert frame[TARGETS].stack().isin([0, 1]).all()
    assert set(frame.loc[frame.label_source.eq('expert'), 'StudyInstanceUID']) == set(expert.StudyInstanceUID) - held_out

names = ['cnn_scratch', 'resnet18_random_frozen', 'resnet18_pretrained_frozen']
labels = ['CNN', 'Random frozen ResNet18', 'Pretrained frozen ResNet18']
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for i, name in enumerate(names):
    values = scores.loc[scores.model.eq(name), 'macro_auc'].to_numpy()
    axes[0].scatter(np.full(len(values), i), values, s=55)
    axes[0].plot([i-.15, i+.15], [values.mean()]*2, color='black')
axes[0].set_xticks(range(3), labels, rotation=20, ha='right')
axes[0].axhline(.5, color='gray', linestyle='--', linewidth=1)
axes[0].set_ylabel('Macro AUROC (58 expert studies, OOF)')
axes[0].set_title('Three training seeds; line = seed mean')
primary = classwise.loc[classwise.seed.eq(42)]
for name, label in zip(names, labels):
    values = primary.loc[primary.model.eq(name)].set_index('target').loc[TARGETS, 'roc_auc']
    axes[1].plot(range(12), values, marker='o', label=label)
axes[1].set_xticks(range(12), TARGETS, rotation=65, ha='right')
axes[1].set_ylabel('Class AUROC (primary seed 42)')
axes[1].axhline(.5, color='gray', linestyle='--', linewidth=1)
axes[1].legend(fontsize=8)
fig.suptitle('Expert-only controlled comparison; weak cohort not used here')
fig.tight_layout()
fig.savefig(audit_dir / 'controlled_comparison.png', dpi=180, bbox_inches='tight')
plt.show()
summary = scores.groupby('model').agg(macro_auc_seed_mean=('macro_auc', 'mean'),
    macro_auc_seed_sd=('macro_auc', 'std'), macro_ap_seed_mean=('macro_ap', 'mean'))
summary.to_csv(audit_dir / 'comparison_seed_summary.csv')
print(summary.to_string())
print(intervals.to_string(index=False))
print(cohorts.to_string(index=False))
(audit_dir / 'completion.json').write_text(json.dumps({
    'status': 'complete', 'expert_studies': len(expert), 'report_extractions': len(weak),
    'controlled_comparison': 'Expert-only; frozen ResNet18 features versus end-to-end CNN; four epochs.',
    'additional_weak_studies_by_fold': cohorts[['fold', 'usable_weak_train']].to_dict('records'),
    'limits': ['Weak labels are not expert ground truth.',
               'Expanded-cohort model training has not been performed.',
               'Unsupported proposal targets are excluded.',
               'Study-disjoint folds do not verify patient-disjointness.',
               'Paired conditional intervals do not establish superiority.']}, indent=2))
print('PASS: full extraction count, label masking, expert-only held-out evaluation, and fold exclusions verified.')
