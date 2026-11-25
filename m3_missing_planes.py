"""Standalone post-training audit for saved Module 1 Version 11 artifacts.

Run this cell only; no training or temporary weak-study cache is needed.
Grad-CAM: Selvaraju et al., ICCV 2017, final ResNet18 residual layer.
https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html
"""
from pathlib import Path
import itertools
import json
import hashlib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib.pyplot as plt
TARGETS = ['ACL', 'MCL', 'Medial Meniscus', 'Lateral Meniscus', 'Medial OA', 'Lateral OA', 'PF OA', 'Effusion', 'Synovitis', "Baker's", 'Contusion', 'Fracture']
PLANES = ['Sagittal', 'Coronal', 'Axial']
OUT = Path('/kaggle/working/m3_missing_planes')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def locate_artifacts():
    roots = [Path('/kaggle/working')]
    roots += [p.parent for pattern in ('*/rsna_expert_multislice_224.npz', '*/*/rsna_expert_multislice_224.npz', '*/*/*/rsna_expert_multislice_224.npz', '*/*/*/*/rsna_expert_multislice_224.npz') for p in Path('/kaggle/input').glob(pattern)]
    for root in roots:
        if (root / 'm3_slice_fusion/shared_frozen_encoder.pt').is_file() and (root / 'rsna_expert_multislice_224.npz').is_file():
            return root
    raise FileNotFoundError('Attach saved Module 1 Version 11 output as notebook input. Need expert NPZ, manifest, split and m3_slice_fusion checkpoints. Do not rerun training.')

class AuditModel(nn.Module):

    def __init__(self, encoder_state, head_state):
        super().__init__()
        self.encoder = nn.Sequential(*list(resnet18(weights=None).children())[:-1], nn.Flatten())
        self.encoder.load_state_dict(encoder_state['encoder'])
        self.register_buffer('mean', encoder_state['mean'])
        self.register_buffer('std', encoder_state['std'])
        self.head = nn.Sequential(nn.Linear(1536, 64), nn.SiLU(), nn.Dropout(0.25), nn.Linear(64, 12))
        self.head.load_state_dict({k.removeprefix('head.'): v for k, v in head_state.items()})
        self.requires_grad_(False)
        self.eval()

    def features(self, x):
        rgb = x.reshape(-1, 1, 224, 224).float().div(255).repeat(1, 3, 1, 1)
        chunks = [self.encoder((p - self.mean) / self.std) for p in rgb.split(8)]
        return torch.cat(chunks).reshape(len(x), 3, 8, 512).mean(2)

    def predict_features(self, features, present):
        present = torch.as_tensor(present, dtype=torch.bool, device=features.device)
        if present.shape != (3,) or not present.any():
            raise ValueError('At least one MRI plane must be available')
        return self.head((features * present[None, :, None]).flatten(1))

def class_metrics(y, p):
    return pd.DataFrame([{'target': t, 'roc_auc': roc_auc_score(y[:, j], p[:, j]), 'average_precision': average_precision_score(y[:, j], p[:, j]), 'sensitivity_at_0_5': float((p[y[:, j] == 1, j] >= 0.5).mean()), 'specificity_at_0_5': float((p[y[:, j] == 0, j] < 0.5).mean())} for j, t in enumerate(TARGETS)])

def run_missing_planes():
    root = locate_artifacts()
    OUT.mkdir(parents=True, exist_ok=True)
    source = root / 'm3_slice_fusion'
    manifest = pd.read_csv(root / 'rsna_labeled_manifest.csv', dtype={'StudyInstanceUID': str})
    split = pd.read_csv(root / 'rsna_expert_3fold_split.csv', dtype={'StudyInstanceUID': str})
    folds = manifest[['StudyInstanceUID']].merge(split, on='StudyInstanceUID', validate='one_to_one').fold.to_numpy()
    with np.load(root / 'rsna_expert_multislice_224.npz', allow_pickle=False) as saved:
        images, y = (saved['images'], saved['labels'].astype(np.float32))
    assert images.shape == (58, 3, 8, 224, 224) and images.dtype == np.uint8
    assert np.array_equal(y, manifest[TARGETS].to_numpy(dtype=np.float32))
    assert set(folds) == {0, 1, 2}
    encoder = torch.load(source / 'shared_frozen_encoder.pt', map_location='cpu', weights_only=False)
    cases = [int(np.flatnonzero(folds == fold)[0]) for fold in range(3)]
    scenarios = {'all_planes': (True, True, True)}
    for n in (1, 2):
        for missing in itertools.combinations(range(3), n):
            scenarios['missing_' + '_'.join((PLANES[j] for j in missing))] = tuple((j not in missing for j in range(3)))
    records, details, cam_records, provenance = ([], [], [], [])
    predictions = {}
    for seed in (42, 43, 44):
        oof = {name: np.full(y.shape, np.nan, dtype=np.float32) for name in scenarios}
        seen = np.zeros(len(y), dtype=int)
        original = pd.read_csv(source / f'mean_seed{seed}_oof_PRIVATE.csv', dtype={'StudyInstanceUID': str})
        assert original.StudyInstanceUID.tolist() == manifest.StudyInstanceUID.tolist()
        assert np.array_equal(original.fold.to_numpy(), folds)
        for fold in range(3):
            checkpoint = source / f'mean_seed{seed}_fold{fold}.pt'
            state = torch.load(checkpoint, map_location='cpu', weights_only=False)
            assert state['seed'] == seed and state['fold'] == fold and (state['mode'] == 'mean')
            provenance.append({'checkpoint': checkpoint.name, 'sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(), 'protocol_hash': state['protocol_hash'], 'frame_hash': state['frame_hash']})
            model = AuditModel(encoder, state['state_dict']).to(DEVICE).eval()
            idx = np.flatnonzero(folds == fold)
            seen[idx] += 1
            with torch.no_grad():
                for row in idx:
                    x = torch.from_numpy(images[row:row + 1]).to(DEVICE)
                    feat = model.features(x)
                    assert torch.isfinite(feat).all()
                    for name, present in scenarios.items():
                        oof[name][row] = model.predict_features(feat, present).sigmoid().cpu().numpy()[0]
                try:
                    model.predict_features(feat, [False] * 3)
                except ValueError:
                    pass
                else:
                    raise AssertionError('All-absent input was accepted')
                changed = feat.clone()
                changed[:, 0] = 1000000.0
                assert torch.equal(model.predict_features(feat, [False, True, True]), model.predict_features(changed, [False, True, True]))
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f'Completed seed={seed}, held-out fold={fold}', flush=True)
        assert (seen == 1).all()
        assert np.allclose(oof['all_planes'], original[TARGETS].to_numpy(), atol=5e-05, rtol=0.0001), 'Baseline failed replay'
        baseline = class_metrics(y, oof['all_planes']).roc_auc.mean()
        for name, p in oof.items():
            assert np.isfinite(p).all()
            detail = class_metrics(y, p)
            detail.insert(0, 'scenario', name)
            detail.insert(0, 'seed', seed)
            details.append(detail)
            records.append({'seed': seed, 'scenario': name, 'macro_auc': detail.roc_auc.mean(), 'macro_ap': detail.average_precision.mean(), 'auc_delta_from_all': detail.roc_auc.mean() - baseline, 'mean_absolute_probability_change': float(np.abs(p - oof['all_planes']).mean())})
            frame = pd.DataFrame(p, columns=TARGETS)
            frame.insert(0, 'fold', folds)
            frame.insert(0, 'StudyInstanceUID', manifest.StudyInstanceUID)
            frame.to_csv(OUT / f'{name}_seed{seed}_oof_PRIVATE.csv', index=False)
            predictions[seed, name] = p
    result = pd.DataFrame(records)
    result.to_csv(OUT / 'missing_plane_by_seed.csv', index=False)
    pd.concat(details).to_csv(OUT / 'missing_plane_classwise.csv', index=False)
    
    summary = result.groupby('scenario').agg(auc_mean=('macro_auc', 'mean'), auc_seed_sd=('macro_auc', 'std'), ap_mean=('macro_ap', 'mean'), delta_mean=('auc_delta_from_all', 'mean'))
    summary.to_csv(OUT / 'missing_plane_summary.csv')
    rng = np.random.default_rng(2026)
    intervals = []
    for name in scenarios:
        if name == 'all_planes':
            continue
        draws = []
        for _ in range(2000):
            ix = rng.integers(0, len(y), len(y))
            valid = [j for j in range(12) if len(np.unique(y[ix, j])) == 2]
            if len(valid) != 12:
                continue
            draws.append(np.mean([roc_auc_score(y[ix, j], predictions[42, name][ix, j]) - roc_auc_score(y[ix, j], predictions[42, 'all_planes'][ix, j]) for j in valid]))
        assert len(draws) >= 500, 'Too few valid all-target bootstrap samples'
        lo, hi = np.quantile(draws, [0.025, 0.975])
        point = float(result.loc[(result.seed == 42) & (result.scenario == name), 'auc_delta_from_all'].iloc[0])
        intervals.append({'scenario': name, 'seed': 42, 'auc_delta_from_all': point, 'ci95_low': lo, 'ci95_high': hi, 'accepted_resamples': len(draws), 'interpretation': 'Exploratory conditional CI; no retraining, patient clustering or multiplicity adjustment'})
    pd.DataFrame(intervals).to_csv(OUT / 'missing_plane_conditional_intervals.csv', index=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(summary.index, summary.auc_mean, xerr=summary.auc_seed_sd)
    ax.set(xlabel='Macro AUROC (mean and SD across three training seeds)', xlim=(0, 1), title='58 expert studies: held-out missing-plane stress test')
    fig.tight_layout()
    fig.savefig(OUT / 'missing_plane_comparison.png', dpi=160)
    plt.close(fig)
    audit = {'status': 'complete', 'model': 'Version11 mean pooling frozen ResNet18', 'baseline_checkpoints_replayed': 9, 'studies': 58, 'seeds': [42, 43, 44], 'scenarios': scenarios, 'missing_plane_policy': 'Zero the missing plane pooled feature vector; no rescaling or retraining.', 'limitations': ['Simulated absence on complete studies; not clinical missingness.', 'Model was trained with all planes; this measures degradation, not robustness certification.', 'Study-disjoint only; patient mapping unverified. Only 58 expert studies.'], 'source_root': str(root), 'checkpoints': provenance, 'encoder_sha256': hashlib.sha256((source / 'shared_frozen_encoder.pt').read_bytes()).hexdigest()}
    (OUT / 'completion.json').write_text(json.dumps(audit, indent=2))
    print(summary.to_string(), flush=True)
    print('PASS: 9 baseline checkpoint replays; 7 scenarios; all-absent rejection and missing-feature exclusion.', flush=True)
    return summary
if __name__ == '__main__':
    run_missing_planes()
