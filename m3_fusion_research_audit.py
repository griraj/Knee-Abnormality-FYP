"""Final fusion audit and source-linked comparison with the FYP's research papers.

Run after run_slice_fusion(). Research comparisons are contextual, not a
cross-dataset leaderboard or a claim to reproduce the full published systems.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

fusion_path = Path('/kaggle/working/m3_slice_fusion')
completion = json.loads((fusion_path/'completion.json').read_text())
assert completion['status']=='complete' and completion['checkpoints_reloaded_via_images']==27
assert len(list(fusion_path.glob('*_seed*_fold*.pt')))==27
scores = pd.read_csv(fusion_path/'summary_by_seed.csv')
details = pd.read_csv(fusion_path/'classwise_by_seed.csv')
intervals = pd.read_csv(fusion_path/'paired_primary_seed_intervals.csv')
assert len(scores)==9 and len(details)==108
assert scores[['macro_auc','macro_ap']].notna().all().all()
manifest = pd.read_csv('/kaggle/working/rsna_labeled_manifest.csv',dtype={'StudyInstanceUID':str})
split = pd.read_csv('/kaggle/working/rsna_expert_3fold_split.csv',dtype={'StudyInstanceUID':str})
parameter_rows = []
for mode in FUSION_MODES:
    module = SliceFusionHead(mode)
    parameter_rows.append({'mode':mode,'trainable_parameters':sum(p.numel() for p in module.parameters())})
    for seed in FUSION_SEEDS:
        oof = pd.read_csv(fusion_path/f'{mode}_seed{seed}_oof_PRIVATE.csv',dtype={'StudyInstanceUID':str})
        assert len(oof)==58 and not oof.StudyInstanceUID.duplicated().any()
        assert set(oof.StudyInstanceUID)==set(manifest.StudyInstanceUID)
        assert np.isfinite(oof[TARGETS].to_numpy()).all()
        expected = oof[['StudyInstanceUID']].merge(split,on='StudyInstanceUID',validate='one_to_one').fold
        assert np.array_equal(oof.fold.to_numpy(),expected.to_numpy())
        for fold in range(3):
            training = pd.read_csv(Path('/kaggle/working/m3_expanded_comparison')/f'fold_{fold}_training_manifest_PRIVATE.csv',dtype={'StudyInstanceUID':str})
            assert set(training.StudyInstanceUID).isdisjoint(oof.loc[oof.fold.eq(fold),'StudyInstanceUID'])
        if mode=='gated_attention':
            attention = np.load(fusion_path/f'attention_seed{seed}_PRIVATE.npz',allow_pickle=False)
            assert np.array_equal(attention['study_ids'],oof.StudyInstanceUID.to_numpy())
            assert np.isfinite(attention['weights']).all()
            assert np.allclose(attention['weights'].sum(2),1,atol=1e-6)
            assert np.max(np.abs(attention['weights']-1/8))>1e-5
pd.DataFrame(parameter_rows).to_csv(fusion_path/'trainable_parameters.csv',index=False)
class_summary = details.groupby(['mode','target']).agg(auc_mean=('roc_auc','mean'),auc_seed_sd=('roc_auc','std'),
    ap_mean=('average_precision','mean'),sensitivity_at_0_5_mean=('sensitivity_at_0_5','mean'),
    specificity_at_0_5_mean=('specificity_at_0_5','mean'))
class_summary.to_csv(fusion_path/'classwise_seed_summary.csv')

fig, axes = plt.subplots(1,2,figsize=(13,5))
for i,mode in enumerate(FUSION_MODES):
    values = scores.loc[scores['mode'].eq(mode),'macro_auc'].to_numpy()
    axes[0].scatter(np.full(len(values),i),values,s=60)
    axes[0].plot([i-.15,i+.15],[values.mean()]*2,color='black')
    axes[1].plot(range(12),class_summary.loc[mode].reindex(TARGETS).auc_mean,marker='o',label=mode)
axes[0].set_xticks(range(3),['Mean','Max (MRNet-inspired)','Gated attention'],rotation=15)
axes[0].set_ylabel('Expert-only OOF macro AUROC')
axes[0].set_title('Matched slice-fusion ablation; three seeds')
axes[1].set_xticks(range(12),TARGETS,rotation=65,ha='right')
axes[1].set_ylabel('Class AUROC (mean across three seeds)')
axes[1].legend(fontsize=8)
for axis in axes:
    axis.axhline(.5,color='gray',linestyle='--',linewidth=1)
fig.tight_layout()
fig.savefig(fusion_path/'fusion_comparison.png',dpi=180,bbox_inches='tight')
plt.show()

# A deterministic held-out example, selected by fold/order rather than results.
attention = np.load(fusion_path/'attention_seed42_PRIVATE.npz',allow_pickle=False)
example = int(np.flatnonzero(attention['fold']==0)[0])
weights = attention['weights'][example]
fig, axes = plt.subplots(1,3,figsize=(12,3),sharey=True)
for plane,axis,values in zip(['Sagittal','Coronal','Axial'],axes,weights):
    axis.bar(np.arange(1,9),values)
    axis.axhline(1/8,color='gray',linestyle='--')
    axis.set_title(plane)
    axis.set_xlabel('Sampled slice slot')
axes[0].set_ylabel('Learned pooling weight')
fig.suptitle('Held-out example A, fold 0 / seed 42; weights are not lesion localization')
fig.tight_layout()
fig.savefig(fusion_path/'held_out_attention_weights.png',dpi=180,bbox_inches='tight')
plt.show()
entropy_rows = []
for seed in FUSION_SEEDS:
    weights = np.load(fusion_path/f'attention_seed{seed}_PRIVATE.npz',allow_pickle=False)['weights']
    entropy = -(weights*np.log(weights.clip(1e-12))).sum(2)/np.log(8)
    for i,plane in enumerate(['Sagittal','Coronal','Axial']):
        entropy_rows.append({'seed':seed,'plane':plane,'mean_normalized_entropy':float(entropy[:,i].mean()),
                             'mean_largest_slice_weight':float(weights[:,i].max(1).mean())})
pd.DataFrame(entropy_rows).to_csv(fusion_path/'attention_summary.csv',index=False)

# Concise paraphrases of primary sources; reported metrics keep their own scope.
papers = [
 {'paper':'MRNet — Bien et al., 2018','cohort':'1370 Stanford exams; 120-exam internal validation',
  'targets':'Abnormality, ACL tear, meniscal tear',
  'method':'Fine-tuned AlexNet per task/series; spatial average pooling, slice max pooling; logistic regression combines series predictions.',
  'published_result':'Internal task AUROCs: .937 / .965 / .847 (abnormality / ACL / meniscus).',
  'our_comparison':'Max-pooling adaptation isolates aggregation on our ResNet18 features; different backbone, head, targets, slice sampling and cohort. Not a full reproduction.',
  'source':'https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002699'},
 {'paper':'CoPAS — Qiu et al., 2024','cohort':'1748 patients, five centres; 773 train / 110 validation / 220 internal test; 645 external',
  'targets':'12 findings including PCL, LCL, plica, fat-pad and retinaculum injury; not the RSNA 12-label schema',
  'method':'Meniscus ROI cropping, rotated volumes, 3D ResNet18 and cross-plane/cross-sequence attention with plane–abnormality correlation mining.',
  'published_result':'Own 12-task mean AUROC: .812 internal; .721 / .726 on two external configurations.',
  'our_comparison':'Our within-plane slice attention uses one series per plane and a frozen 2D encoder; no co-plane volume or sequence-attention reproduction.',
  'source':'https://www.nature.com/articles/s41467-024-51888-4'},
 {'paper':'KAMRNet — Xie et al., 2025','cohort':'13419 patients / 14962 examinations; patient-grouped internal and external evaluation',
  'targets':'Nine findings; primary meniscal tear/cartilage defect/ACL, plus six secondary findings',
  'method':'3D U-Net meniscus localization followed by nine separately trained ResNet-based classifiers with coarse-to-fine attention-guided object localization and multi-plane fusion.',
  'published_result':'Internal primary/secondary AUROC .898/.815; external-I .852/.744; external-II .812/.774.',
  'our_comparison':'We lack matching localization annotations and several target labels; architectural and evidence-scale comparison only. No KAMRNet reproduction or radiologist-equivalence claim.',
  'source':'https://pmc.ncbi.nlm.nih.gov/articles/PMC12508577/'},
 {'paper':'Gated attention MIL — Ilse et al., 2018','cohort':'MIL benchmarks, MNIST bags and histopathology; not a knee-MRI benchmark',
  'targets':'Bag-level classification',
  'method':'Learned, permutation-invariant weighting of instance embeddings; gated attention motivates the implemented tanh/sigmoid pooling.',
  'published_result':'No knee-MRI score is transferred into this comparison.',
  'our_comparison':'Adapted to eight slices within each plane; shared target-agnostic weights, followed by plane concatenation. Attention weights are not validated localization.',
  'source':'https://proceedings.mlr.press/v80/ilse18a.html'}
]
for paper in papers:
    paper['official_code_or_project'] = {
        'MRNet — Bien et al., 2018':'https://stanfordmlgroup.github.io/projects/MRNet/',
        'CoPAS — Qiu et al., 2024':'https://github.com/zqiuak/CoPAS',
        'KAMRNet — Xie et al., 2025':'https://github.com/zqiuak/KAMRNet',
        'Gated attention MIL — Ilse et al., 2018':'https://proceedings.mlr.press/v80/ilse18a.html'
    }[paper['paper']]
pd.DataFrame(papers).to_csv(fusion_path/'research_paper_comparison.csv',index=False)
(fusion_path/'research_sources.json').write_text(json.dumps(papers,indent=2))
mapping = [
 {'paper_target':'ACL / MCL injury','our_scope':'ACL / MCL','status':'Related targets; severity/reference-standard definitions still differ.'},
 {'paper_target':'Meniscal tear','our_scope':'Medial Meniscus and Lateral Meniscus','status':'Separate labels; no validated unified-meniscus metric used.'},
 {'paper_target':'Cartilage defect','our_scope':'Medial/Lateral/PF OA','status':'Not equivalent; do not substitute OA for cartilage injury.'},
 {'paper_target':'General cyst','our_scope':"Baker's",'status':"Baker's cyst is narrower; not an equivalent target."},
 {'paper_target':'Synovial plica','our_scope':'Synovitis','status':'Not equivalent; plica target absent.'},
 {'paper_target':'PCL/LCL/IFP/patellar retinaculum injury','our_scope':'Unavailable','status':'Excluded; no synthetic target substitution.'},
 {'paper_target':'General abnormality','our_scope':'No matching target','status':'Any-of-12 would not reproduce the MRNet abnormality definition.'},
 {'paper_target':'Effusion / contusion','our_scope':'Effusion / Contusion','status':'Related task names; cohort and reference standard remain different.'}
]
pd.DataFrame(mapping).to_csv(fusion_path/'paper_target_compatibility.csv',index=False)
display(Markdown('## Research-paper comparison\n\n'
    'These are contextual comparisons, not a cross-dataset leaderboard. Only our mean/max/attention ablation uses '
    'the same cohorts, labels, features and training protocol. Different label counts do not imply identical targets.'))
display(pd.DataFrame(papers))
display(pd.DataFrame(mapping))
display(Markdown('### Primary sources\n\n' + '\n'.join(
    f"- [{paper['paper']}]({paper['source']})" for paper in papers)))
print('Matched fusion results:')
print(pd.read_csv(fusion_path/'seed_summary.csv').to_string(index=False))
print(intervals.to_string(index=False))
print('Trainable parameters:')
print(pd.DataFrame(parameter_rows).to_string(index=False))
primary = intervals.loc[intervals.contrast.eq('attention_minus_mean')].iloc[0]
if primary.conditional_ci95_lower > 0:
    conclusion = 'The conditional primary interval favours attention; independent validation is still required.'
elif primary.conditional_ci95_upper < 0:
    conclusion = 'The conditional primary interval favours mean pooling; attention should not replace the baseline on this evidence.'
else:
    conclusion = 'The conditional primary interval includes zero; a reliable attention-over-mean improvement is not established.'
print(conclusion)
(fusion_path/'final_audit.json').write_text(json.dumps({'status':'passed','checkpoints':27,
    'expert_oof_studies_per_mode_seed':58,'attention_weights_normalized_and_learned':True,
    'paper_review':['MRNet','CoPAS','KAMRNet','Ilse2018 gated MIL'],
    'interpretation':conclusion,'scope':'Implemented and evaluated learned fusion, not a guaranteed performance gain.'},indent=2))
print('PASS: fusion experiment and research comparison audited.')
