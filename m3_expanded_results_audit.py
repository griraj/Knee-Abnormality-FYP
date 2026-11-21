"""Execute only after the expanded-pool experiment finishes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

result_dir = Path('/kaggle/working/m3_expanded_comparison')
complete = json.loads((result_dir / 'completion.json').read_text())
assert complete['status'] == 'complete' and complete['checkpoints_reloaded'] == 18
scores = pd.read_csv(result_dir / 'summary_by_seed.csv')
details = pd.read_csv(result_dir / 'classwise_by_seed.csv')
interval = pd.read_csv(result_dir / 'paired_primary_seed_intervals.csv')
actual = pd.read_csv(result_dir / 'actual_training_cohorts.csv')
assert len(scores) == 6 and scores[['macro_auc', 'macro_ap']].notna().all().all()
assert len(list(result_dir.glob('*_fold*.pt'))) == 18
assert len(details) == 6*12
expert_manifest = pd.read_csv('/kaggle/working/rsna_labeled_manifest.csv', dtype={'StudyInstanceUID': str})
split = pd.read_csv('/kaggle/working/rsna_expert_3fold_split.csv', dtype={'StudyInstanceUID': str})
for fold in range(3):
    frame = pd.read_csv(result_dir / f'fold_{fold}_training_manifest_PRIVATE.csv', dtype={'StudyInstanceUID': str})
    held_out = set(split.loc[split.fold.eq(fold), 'StudyInstanceUID'])
    assert set(frame.StudyInstanceUID).isdisjoint(held_out)
    assert not frame.StudyInstanceUID.duplicated().any()
    assert frame[TARGETS].stack().isin([0, 1]).all()
    assert set(frame.loc[frame.label_source.eq('expert'), 'StudyInstanceUID']) == set(expert_manifest.StudyInstanceUID)-held_out
    for seed in [42, 43, 44]:
        draws = np.load(result_dir / f'sampling_seed{seed}_fold{fold}.npy')
        kinds = frame.label_source.eq('expert').to_numpy()
        assert np.all(kinds[draws].reshape(-1, 4).sum(1) == 2)
for model in ['cnn_scratch', 'resnet18_pretrained_frozen']:
    for seed in [42, 43, 44]:
        predictions = pd.read_csv(result_dir / f'{model}_seed{seed}_oof_PRIVATE.csv', dtype={'StudyInstanceUID': str})
        assert len(predictions) == 58 and not predictions.StudyInstanceUID.duplicated().any()
        assert set(predictions.StudyInstanceUID) == set(expert_manifest.StudyInstanceUID)
        assert np.isfinite(predictions[TARGETS].to_numpy()).all()
        assert predictions[TARGETS].ge(0).all().all() and predictions[TARGETS].le(1).all().all()
summary = scores.groupby('model').agg(auc_mean=('macro_auc','mean'), auc_seed_sd=('macro_auc','std'),
    ap_mean=('macro_ap','mean'), ap_seed_sd=('macro_ap','std'))
summary.to_csv(result_dir / 'seed_summary.csv')
class_summary = details.groupby(['model','target']).agg(auc_mean=('roc_auc','mean'),
    auc_seed_sd=('roc_auc','std'), ap_mean=('average_precision','mean'),
    sensitivity_at_0_5_mean=('sensitivity_at_0_5','mean'), specificity_at_0_5_mean=('specificity_at_0_5','mean'))
class_summary.to_csv(result_dir / 'classwise_seed_summary.csv')
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for i, (model, label) in enumerate([('cnn_scratch','CNN'),('resnet18_pretrained_frozen','Pretrained frozen ResNet18')]):
    values = scores.loc[scores.model.eq(model),'macro_auc'].to_numpy()
    axes[0].scatter([i]*len(values),values,s=60)
    axes[0].plot([i-.15,i+.15],[values.mean()]*2,color='black')
    target_auc = class_summary.loc[model].reindex(TARGETS).auc_mean
    axes[1].plot(range(12),target_auc,marker='o',label=label)
axes[0].set_xticks([0,1],['CNN','Pretrained frozen ResNet18'])
axes[0].set_ylabel('OOF macro AUROC (expert ground truth only)')
axes[0].set_title('Expanded training pools; three seeds')
axes[1].set_xticks(range(12),TARGETS,rotation=65,ha='right')
axes[1].set_ylabel('Class AUROC (mean across three seeds)')
axes[1].legend(fontsize=8)
for axis in axes:
    axis.axhline(.5,color='gray',linestyle='--',linewidth=1)
fig.suptitle('Same fold-specific weak pools; 58 expert evaluation studies')
fig.tight_layout()
fig.savefig(result_dir / 'expanded_comparison.png',dpi=180,bbox_inches='tight')
plt.show()
print('Expanded experiment:')
print(summary.to_string())
print(interval.to_string(index=False))
print('Actual pixel-validated training cohorts:')
print(actual.to_string(index=False))
print('Class-wise results:')
print(class_summary.to_string())
print('Expert-only Version 7 results (descriptive context; training budgets differ):')
print(pd.read_csv('/kaggle/working/m3_controlled_comparison/summary_by_seed.csv').groupby('model')[['macro_auc','macro_ap']].mean().to_string())
(result_dir / 'final_audit.json').write_text(json.dumps({'status':'passed',
    'checkpoints':18,'oof_studies_per_model_seed':58,'balanced_sampling_verified':True,
    'held_out_experts_excluded_from_training':True,
    'interpretation':'Check the paired interval before claiming a difference. Expanded-vs-expert-only is not a data-only ablation.'},indent=2))
print('PASS: final expanded comparison audit complete.')
