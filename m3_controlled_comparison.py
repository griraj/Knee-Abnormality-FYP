"""Append/run on Kaggle after M3 setup and verified cache/fold preparation.

Controlled comparison of complete learning systems, not a claim that pretraining
alone causes a difference. All models receive identical 224px normalized RGB
slices, mean pooling, plane concatenation, seed schedules, batches and loss.
Adds frozen random ResNet18 as an architecture-matched pretraining control.
"""
from pathlib import Path
import copy
import hashlib
import json
import random
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

TARGETS = ["ACL", "MCL", "Medial Meniscus", "Lateral Meniscus", "Medial OA",
           "Lateral OA", "PF OA", "Effusion", "Synovitis", "Baker's", "Contusion", "Fracture"]
PLANES = ['Sagittal', 'Coronal', 'Axial']
WORK = Path('/kaggle/working')
DEST = WORK / 'm3_controlled_comparison'
DEST.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 43, 44]
EPOCHS, BATCH_SIZE, LR, WEIGHT_DECAY = 4, 4, 1e-3, 1e-4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class MatchedInputModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.frozen = kind != 'cnn_scratch'
        if kind == 'cnn_scratch':
            # Original compact encoder, adapted only from 1 to 3 input channels.
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 8, 3, stride=2, padding=1, bias=False), nn.GroupNorm(4, 8), nn.SiLU(),
                nn.Conv2d(8, 16, 3, stride=2, padding=1, bias=False), nn.GroupNorm(4, 16), nn.SiLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 32), nn.SiLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten())
            feature_dim = 32
        elif kind in {'resnet18_pretrained_frozen', 'resnet18_random_frozen'}:
            weights = ResNet18_Weights.IMAGENET1K_V1 if kind == 'resnet18_pretrained_frozen' else None
            backbone = resnet18(weights=weights)
            self.encoder = nn.Sequential(*list(backbone.children())[:-1], nn.Flatten())
            feature_dim = 512
        else:
            raise ValueError('Unknown model kind')
        self.feature_dim = feature_dim
        self.head = nn.Sequential(nn.Linear(3 * feature_dim, 64), nn.SiLU(), nn.Dropout(0.25), nn.Linear(64, 12))
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(not self.frozen)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.encoder.eval()
        return self

    def encode(self, x):
        if x.dtype != torch.uint8 or x.ndim != 5 or x.shape[1:] != (3, 8, 224, 224):
            raise ValueError('Expected identical uint8 [N,3,8,224,224] MRI inputs')
        n = len(x)
        # Chunk RGB expansion before the encoder to bound GPU activation memory.
        flat = x.reshape(-1, 1, 224, 224)
        parts = []
        for part in flat.split(16):
            rgb = part.float().div(255).repeat(1, 3, 1, 1)
            with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
                parts.append(self.encoder((rgb - self.mean) / self.std))
        return torch.cat(parts).reshape(n, 3, 8, self.feature_dim).mean(2).reshape(n, -1)

    def forward(self, x):
        return self.head(self.encode(x))


def metrics(truth, prediction):
    rows = []
    for i, target in enumerate(TARGETS):
        known = np.isfinite(truth[:, i])
        yi, pi = truth[known, i], prediction[known, i]
        if len(np.unique(yi)) != 2:
            raise ValueError(f'Both expert classes required: {target}')
        tn, fp, fn, tp = confusion_matrix(yi, pi >= 0.5, labels=[0, 1]).ravel()
        rows.append({'target': target, 'positive': int(yi.sum()), 'negative': int(len(yi)-yi.sum()),
                     'roc_auc': roc_auc_score(yi, pi), 'average_precision': average_precision_score(yi, pi),
                     'sensitivity_at_0_5': tp/(tp+fn), 'specificity_at_0_5': tn/(tn+fp)})
    return pd.DataFrame(rows)


def run_comparison():
    manifest_path = WORK / 'rsna_labeled_manifest.csv'
    folds_path = WORK / 'rsna_expert_3fold_split.csv'
    cache_path = WORK / 'rsna_expert_multislice_224.npz'
    for path in (manifest_path, folds_path, cache_path):
        if not path.is_file():
            raise FileNotFoundError(f'Run original preparation first: {path.name}')
    manifest = pd.read_csv(manifest_path, dtype={'StudyInstanceUID': str})
    folds = pd.read_csv(folds_path, dtype={'StudyInstanceUID': str})
    for frame in (manifest, folds):
        if frame.StudyInstanceUID.isna().any() or frame.StudyInstanceUID.duplicated().any():
            raise ValueError('Invalid study identifiers')
    if set(manifest.StudyInstanceUID) != set(folds.StudyInstanceUID):
        raise ValueError('Cohort mismatch')
    manifest = manifest.drop(columns='fold', errors='ignore').merge(folds, on='StudyInstanceUID',
                                                                  sort=False, validate='one_to_one')
    with np.load(cache_path, allow_pickle=False) as data:
        x, y = data['images'], data['labels'].astype(np.float32)
        if 'study_ids' in data and not np.array_equal(data['study_ids'].astype(str), manifest.StudyInstanceUID):
            raise ValueError('Image IDs do not align')
    if x.shape != (len(manifest), 3, 8, 224, 224) or x.dtype != np.uint8:
        raise ValueError('Unexpected cache format')
    if not np.array_equal(y, manifest[TARGETS].to_numpy(dtype=np.float32)) or not np.isin(y, [0, 1]).all():
        raise ValueError('Expert label mismatch')
    fold_ids = manifest['fold'].to_numpy()
    if set(fold_ids) != {0, 1, 2}:
        raise ValueError('Expected three original folds')
    kinds = ['cnn_scratch', 'resnet18_random_frozen', 'resnet18_pretrained_frozen']
    protocol = {'models': kinds, 'seeds': SEEDS, 'primary_seed': SEEDS[0], 'epochs': EPOCHS,
                'batch_size': BATCH_SIZE, 'learning_rate': LR, 'weight_decay': WEIGHT_DECAY,
                'size': 224, 'planes': PLANES, 'slices': 8, 'rgb': 'repeat grayscale',
                'normalization': 'ImageNet mean/std for ALL arms', 'augmentation': 'none',
                'fusion': 'mean within plane; concatenate planes; 64-unit head; dropout 0.25',
                'loss': 'BCE logits; training-only positive weights clipped 1..5',
                'selection': 'fixed final epoch; no held-out epoch or threshold selection',
                'evaluation': 'expert only; paired OOF',
                'folds_sha256': hashlib.sha256(folds_path.read_bytes()).hexdigest(),
                'cache_sha256': hashlib.sha256(cache_path.read_bytes()).hexdigest(),
                'limits': ['58 studies', 'study rather than verified patient grouping',
                           'previously inspected folds; confirmatory independent evaluation unavailable',
                           'legacy cache identity provenance limited without embedded IDs',
                           'CNN and frozen ResNet differ in architecture, head width and trainable capacity',
                           'comparison measures learning systems; not pretraining alone']}
    (DEST / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    summaries, classwise, history, predictions = [], [], [], {}
    for kind in kinds:
        for seed in SEEDS:
            set_seed(seed)
            initial_model = MatchedInputModel(kind).to(DEVICE)
            initial_model.eval()
            initial_state = copy.deepcopy(initial_model.state_dict())
            frozen_features = None
            if initial_model.frozen:
                with torch.no_grad():
                    frozen_features = torch.cat([initial_model.encode(torch.from_numpy(x[i:i+1]).to(DEVICE)).cpu()
                                                 for i in range(len(x))])
            oof = np.full_like(y, np.nan)
            seen = np.zeros(len(y), dtype=int)
            for fold in range(3):
                set_seed(seed + 100 * fold)
                tr, va = np.flatnonzero(fold_ids != fold), np.flatnonzero(fold_ids == fold)
                positive, negative = y[tr].sum(0), len(tr)-y[tr].sum(0)
                if (positive == 0).any() or (negative == 0).any():
                    raise ValueError('Training fold lacks a target class')
                network = MatchedInputModel(kind).to(DEVICE)
                network.load_state_dict(initial_state)
                weights = torch.from_numpy(np.clip(negative/positive, 1, 5)).float().to(DEVICE)
                criterion = nn.BCEWithLogitsLoss(pos_weight=weights)
                train_x = frozen_features[tr] if network.frozen else torch.from_numpy(x[tr])
                loader = DataLoader(TensorDataset(train_x, torch.from_numpy(y[tr])), batch_size=BATCH_SIZE,
                                    shuffle=True, num_workers=0,
                                    generator=torch.Generator().manual_seed(seed + 100 * fold))
                optimizer = torch.optim.AdamW((p for p in network.parameters() if p.requires_grad),
                                              lr=LR, weight_decay=WEIGHT_DECAY)
                for epoch in range(1, EPOCHS+1):
                    network.train()
                    total = 0.0
                    for bx, by in loader:
                        optimizer.zero_grad(set_to_none=True)
                        pred = network.head(bx.to(DEVICE)) if network.frozen else network(bx.to(DEVICE))
                        loss = criterion(pred, by.to(DEVICE))
                        if not torch.isfinite(loss):
                            raise RuntimeError('Nonfinite training loss')
                        loss.backward()
                        optimizer.step()
                        total += loss.item()*len(bx)
                    history.append({'model': kind, 'seed': seed, 'fold': fold, 'epoch': epoch,
                                    'train_loss': total/len(tr)})
                network.eval()
                with torch.no_grad():
                    if network.frozen:
                        prob = network.head(frozen_features[va].to(DEVICE)).sigmoid().cpu().numpy()
                    else:
                        prob = np.concatenate([network(torch.from_numpy(x[va[i:i+BATCH_SIZE]]).to(DEVICE))
                                               .sigmoid().cpu().numpy() for i in range(0, len(va), BATCH_SIZE)])
                oof[va] = prob
                seen[va] += 1
                checkpoint = {'state_dict': {k: v.detach().cpu() for k, v in network.state_dict().items()},
                              'model': kind, 'seed': seed, 'fold': fold, 'protocol': protocol,
                              'validation_indices': va.tolist()}
                checkpoint_path = DEST / f'{kind}_seed{seed}_fold{fold}.pt'
                torch.save(checkpoint, checkpoint_path)
                # Exercise serialization, not just in-memory forward passes.
                restored = MatchedInputModel(kind).to(DEVICE)
                restored.load_state_dict(torch.load(checkpoint_path, map_location='cpu', weights_only=False)['state_dict'])
                restored.eval()
                with torch.no_grad():
                    replay = restored(torch.from_numpy(x[va[:1]]).to(DEVICE)).sigmoid().cpu().numpy()[0]
                if not np.allclose(replay, prob[0], atol=2e-5, rtol=1e-4):
                    raise AssertionError('Saved model does not reproduce prediction')
                del restored, network
                print(f'{kind} seed={seed} fold={fold}: trained and checkpoint verified', flush=True)
            assert (seen == 1).all() and np.isfinite(oof).all()
            predictions[(kind, seed)] = oof
            detail = metrics(y, oof)
            detail.insert(0, 'seed', seed)
            detail.insert(0, 'model', kind)
            classwise.append(detail)
            summaries.append({'model': kind, 'seed': seed, 'macro_auc': detail.roc_auc.mean(),
                              'macro_ap': detail.average_precision.mean()})
            frame = pd.DataFrame(oof, columns=TARGETS)
            frame.insert(0, 'fold', fold_ids)
            frame.insert(0, 'StudyInstanceUID', manifest.StudyInstanceUID.to_numpy())
            frame.to_csv(DEST / f'{kind}_seed{seed}_oof_PRIVATE.csv', index=False)
    pd.DataFrame(history).to_csv(DEST / 'training_history.csv', index=False)
    pd.DataFrame(summaries).to_csv(DEST / 'summary_by_seed.csv', index=False)
    pd.concat(classwise, ignore_index=True).to_csv(DEST / 'classwise_by_seed.csv', index=False)
    print(pd.DataFrame(summaries).to_string(index=False))
    # Primary seed fixed before running. Resample identical study rows for both
    # arms; do NOT pretend the three CV folds are independent sample units.
    a = predictions[('cnn_scratch', SEEDS[0])]
    b = predictions[('resnet18_pretrained_frozen', SEEDS[0])]
    random_control = predictions[('resnet18_random_frozen', SEEDS[0])]
    rng = np.random.default_rng(20261121)
    draws, attempts = [], 0
    while len(draws) < 1000 and attempts < 10000:
        attempts += 1
        idx = rng.integers(0, len(y), size=len(y))
        if np.any(y[idx].sum(0) == 0) or np.any(y[idx].sum(0) == len(idx)):
            continue
        auc = lambda p: np.mean([roc_auc_score(y[idx, j], p[idx, j]) for j in range(12)])
        draws.append([auc(b)-auc(a), auc(b)-auc(random_control)])
    if len(draws) != 1000:
        raise RuntimeError('Insufficient valid paired bootstrap draws')
    intervals = []
    for i, control in enumerate(['cnn_scratch', 'resnet18_random_frozen']):
        control_pred = predictions[(control, SEEDS[0])]
        delta = metrics(y, b).roc_auc.mean()-metrics(y, control_pred).roc_auc.mean()
        lower, upper = np.percentile(np.asarray(draws)[:, i], [2.5, 97.5])
        intervals.append({'contrast': f'pretrained_minus_{control}', 'primary_seed': SEEDS[0],
                          'macro_auc_delta': float(delta), 'conditional_ci95_lower': float(lower),
                          'conditional_ci95_upper': float(upper), 'valid_draws': len(draws),
                          'caveat': 'Conditional on fitted OOF models; ignores retraining dependence and patient clustering.'})
    pd.DataFrame(intervals).to_csv(DEST / 'paired_primary_seed_intervals.csv', index=False)
    print(pd.DataFrame(intervals).to_string(index=False))
    (DEST / 'completion.json').write_text(json.dumps({'status': 'complete', 'models': 3, 'seeds': 3,
                                                     'folds': 3, 'checkpoints_reloaded': 27}, indent=2))
    return pd.DataFrame(summaries), pd.DataFrame(intervals)


if __name__ == '__main__':
    run_comparison()
