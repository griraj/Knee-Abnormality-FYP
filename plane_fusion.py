"""M3 plane-level fusion ablation: feature-level, late and cross-plane attention.

Completes the slide-17 M3 plan ("multi-plane fusion design: late / feature /
attention"). The earlier m3_slice_fusion ablation varied only how the eight
slices inside each plane are pooled; every arm then concatenated the three
planes. Here slice pooling is fixed to the retained mean-pooling baseline and
only the way the three plane embeddings are combined changes:

* concat                - feature-level fusion. Concatenate the three 512-d plane
                          embeddings into the 1536->64->12 head. Identical to the
                          Version 11 mean-pooling model and rerun as the control.
* late                  - decision-level fusion (MRNet-style idea). A separate
                          512->64->12 classifier per plane; the final logit is
                          the mean of the available planes' logits.
* cross_plane_attention - each plane embedding attends to the available plane
                          embeddings (scaled dot-product, 64-d query/key,
                          learned plane-identity embeddings). A per-plane
                          residual gate starts at zero, so this arm starts
                          exactly as the concat model and only departs from it
                          if training finds cross-plane context useful.

Inspired by, but not a reproduction of, MRNet (late combination of per-plane
outputs) and CoPAS (cross-plane attention over 3D volumes).

Run on Kaggle in the Module 1 notebook after the expanded comparison. Required
notebook definitions: TARGETS, DEVICE, set_seed, MatchedInputModel, metrics,
masked_study_loss, expanded_sampling_schedule. The classes and helpers at the
top of this file need only torch/numpy and are unit-tested locally.
"""
from pathlib import Path
import copy
import gc
import hashlib
import itertools
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score

PLANE_NAMES = ['Sagittal', 'Coronal', 'Axial']
PLANE_FUSION_MODES = ['concat', 'late', 'cross_plane_attention']
PLANE_FUSION_SEEDS = [42, 43, 44]
PLANE_FUSION_EPOCHS = 4
PLANE_FUSION_BATCH = 4
PLANE_FUSION_PRIMARY_SEED = 42
BOOTSTRAP_SEED = 20261121
REPLAY_TOLERANCE = dict(atol=5e-5, rtol=1e-4)


def _classifier(in_features, hidden, num_targets):
    # Same layer pattern as MatchedInputModel.head so state dicts are compatible.
    return nn.Sequential(nn.Linear(in_features, hidden), nn.SiLU(),
                         nn.Dropout(.25), nn.Linear(hidden, num_targets))


def plane_scenarios():
    """All seven nonempty plane-availability masks, named as in m3_missing_planes."""
    scenarios = {'all_planes': (True, True, True)}
    for n in (1, 2):
        for missing in itertools.combinations(range(3), n):
            name = 'missing_' + '_'.join(PLANE_NAMES[j] for j in missing)
            scenarios[name] = tuple(j not in missing for j in range(3))
    return scenarios


class PlaneFusionHead(nn.Module):
    """Combine per-plane embeddings h [batch, 3, feature_dim] into target logits.

    plane_mask [batch, 3] (bool) marks available planes. Unavailable planes have
    no influence on the output in every mode; at least one plane is required.
    """

    def __init__(self, mode, num_targets=12, feature_dim=512, planes=3, hidden=64, attention_dim=64):
        super().__init__()
        if mode not in PLANE_FUSION_MODES:
            raise ValueError(f'Unknown plane fusion mode: {mode}')
        self.mode, self.feature_dim, self.planes = mode, feature_dim, planes
        self.attention_dim = attention_dim
        if mode == 'late':
            self.plane_heads = nn.ModuleList(_classifier(feature_dim, hidden, num_targets) for _ in range(planes))
        else:
            self.head = _classifier(planes * feature_dim, hidden, num_targets)
        if mode == 'cross_plane_attention':
            self.norm = nn.LayerNorm(feature_dim)
            self.plane_embedding = nn.Parameter(torch.empty(planes, feature_dim))
            nn.init.normal_(self.plane_embedding, std=.02)
            self.query = nn.Linear(feature_dim, attention_dim)
            self.key = nn.Linear(feature_dim, attention_dim)
            # Zero gate: output equals the concat model until training opens it.
            self.gate = nn.Parameter(torch.zeros(planes))

    def _check(self, h, plane_mask):
        if h.ndim != 3 or h.shape[1] != self.planes or h.shape[2] != self.feature_dim:
            raise ValueError(f'Expected [batch, {self.planes} planes, {self.feature_dim}] plane features')
        if not torch.isfinite(h).all():
            raise ValueError('Nonfinite plane features')
        if plane_mask is None:
            return torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
        if plane_mask.dtype != torch.bool or plane_mask.shape != h.shape[:2]:
            raise ValueError('plane_mask must be a boolean [batch, planes] tensor')
        if not plane_mask.any(1).all():
            raise ValueError('At least one MRI plane must be available')
        return plane_mask

    def forward(self, h, plane_mask=None, return_attention=False):
        mask = self._check(h, plane_mask)
        present = mask[..., None]
        visible = torch.where(present, h, torch.zeros_like(h))
        attention = None
        if self.mode == 'concat':
            logits = self.head(visible.flatten(1))
        elif self.mode == 'late':
            per_plane = torch.stack([head(visible[:, p]) for p, head in enumerate(self.plane_heads)], 1)
            per_plane = torch.where(present, per_plane, torch.zeros_like(per_plane))
            logits = per_plane.sum(1) / mask.sum(1, keepdim=True).to(h.dtype)
        else:
            tokens = self.norm(visible + self.plane_embedding)
            scores = self.query(tokens) @ self.key(tokens).transpose(1, 2) / math.sqrt(self.attention_dim)
            # Keys of unavailable planes are excluded; each query keeps >=1 key.
            attention = torch.softmax(scores.masked_fill(~mask[:, None, :], -torch.inf), dim=-1)
            context = attention @ visible
            fused = visible + self.gate[None, :, None] * context
            fused = torch.where(present, fused, torch.zeros_like(fused))
            logits = self.head(fused.flatten(1))
        return (logits, attention) if return_attention else logits


def parameter_count(mode):
    return sum(p.numel() for p in PlaneFusionHead(mode).parameters())


def paired_macro_auc_bootstrap(y, candidate, control, rng, draws=1000, max_attempts=10000):
    """Study-level paired bootstrap of macro AUROC(candidate) - AUROC(control).

    Resamples that lack a class for any target are skipped (as in the earlier
    M3 contrasts). Conditional on the fitted OOF models.
    """
    deltas = []
    for _ in range(max_attempts):
        index = rng.integers(0, len(y), len(y))
        sample = y[index]
        if np.any(sample.sum(0) == 0) or np.any(sample.sum(0) == len(index)):
            continue
        deltas.append(np.mean([roc_auc_score(sample[:, j], candidate[index, j]) - roc_auc_score(sample[:, j], control[index, j])
                               for j in range(y.shape[1])]))
        if len(deltas) == draws:
            break
    if len(deltas) != draws:
        raise RuntimeError('Too few valid bootstrap resamples')
    lower, upper = np.percentile(deltas, [2.5, 97.5])
    return float(lower), float(upper), len(deltas)


def plane_fusion_runtime_checks():
    """Synthetic CPU checks of the fusion heads; no data needed."""
    torch.manual_seed(7)
    h = torch.randn(4, 3, 512)
    concat = PlaneFusionHead('concat').eval()
    attention = PlaneFusionHead('cross_plane_attention').eval()
    attention.head.load_state_dict(concat.head.state_dict())
    assert torch.equal(concat(h), attention(h)), 'Zero-gate attention must equal concat'
    late = PlaneFusionHead('late').eval()
    per_plane = torch.stack([late.plane_heads[p](h[:, p]) for p in range(3)], 1)
    assert torch.allclose(late(h), per_plane.mean(1), atol=1e-6)
    only_axial = torch.tensor([[False, False, True]]).expand(4, 3)
    assert torch.allclose(late(h, only_axial), per_plane[:, 2], atol=1e-6)
    nn.init.normal_(attention.gate, std=1.)
    _, weights = attention(h, return_attention=True)
    assert torch.allclose(weights.sum(-1), torch.ones(4, 3), atol=1e-6)
    for mode, module in (('concat', concat), ('late', late), ('cross_plane_attention', attention)):
        for present in plane_scenarios().values():
            mask = torch.tensor([present]).expand(4, 3)
            changed = h.clone()
            changed[:, [j for j in range(3) if not present[j]]] = 1e6
            assert torch.equal(module(h, mask), module(changed, mask)), f'{mode}: absent plane leaked'
        for bad in (torch.zeros(4, 3, dtype=torch.bool), torch.ones(4, 3)):
            try:
                module(h, bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f'{mode}: invalid mask accepted')
    _, weights = attention(h, torch.tensor([[True, False, True]]).expand(4, 3), return_attention=True)
    assert torch.all(weights[:, :, 1] == 0), 'Absent plane received attention'
    fresh = PlaneFusionHead('cross_plane_attention').train()
    fresh(h).sum().backward()
    assert fresh.gate.grad.abs().sum() > 0, 'Gate must receive gradient at initialization'
    print('PASS: zero-gate attention == concat, late averaging, missing-plane exclusion, '
          'all-absent rejection, normalized attention, gate gradient.', flush=True)


# ---------------------------------------------------------------------------
# Kaggle experiment. Uses notebook definitions listed in the module docstring.
# ---------------------------------------------------------------------------

def _require_notebook_definitions():
    needed = ['TARGETS', 'DEVICE', 'set_seed', 'MatchedInputModel', 'metrics',
              'masked_study_loss', 'expanded_sampling_schedule']
    missing = [name for name in needed if name not in globals()]
    if missing:
        raise NameError(f'Run the expanded-training definitions cell first; missing {missing}. '
                        'Paste this file into a notebook cell rather than importing it.')


class SharedFrozenEncoder(nn.Module):
    """Rebuild the saved frozen ResNet18 for the image-path checks (no download)."""

    def __init__(self, saved):
        super().__init__()
        from torchvision.models import resnet18
        self.encoder = nn.Sequential(*list(resnet18(weights=None).children())[:-1], nn.Flatten())
        self.encoder.load_state_dict(saved['encoder'])
        self.register_buffer('mean', saved['mean'])
        self.register_buffer('std', saved['std'])
        self.requires_grad_(False)
        self.eval()

    def forward(self, images):
        if images.dtype != torch.uint8 or images.shape[1:] != (3, 8, 224, 224):
            raise ValueError('Expected uint8 [N,3,8,224,224] MRI input')
        parts = []
        for x in images.reshape(-1, 1, 224, 224).split(16):
            rgb = x.float().div(255).repeat(1, 3, 1, 1)
            parts.append(self.encoder((rgb - self.mean) / self.std))
        return torch.cat(parts).reshape(len(images), 3, 8, 512).mean(2)


def load_plane_features(work, out, required_ids):
    """Per-plane mean-pooled frozen ResNet18 features for every required study.

    Reuses a saved private copy if present; otherwise extracts it from the
    expanded comparison's temporary feature cache and saves it, so later
    sessions do not need the 4,000-study image cache.
    """
    saved_path = out / 'plane_features_PRIVATE.npz'
    provenance = json.loads((work / 'm3_expanded_comparison/cache_provenance.json').read_text())
    expected_hash = provenance['image_identity_sha256']
    if saved_path.is_file():
        with np.load(saved_path, allow_pickle=False) as saved:
            ids, features = saved['ids'].astype(str), saved['features']
            image_hash = str(saved['image_identity_sha256'])
        source = 'saved plane_features_PRIVATE.npz'
    else:
        cache = Path('/tmp/m3_expanded_cache')
        meta_path, feature_path = cache / 'pretrained_features_ids.json', cache / 'pretrained_features.npy'
        if not (meta_path.is_file() and feature_path.is_file()):
            raise FileNotFoundError(
                'No plane-feature cache. In this session rerun the expanded-training cells '
                '(prepare cache + run_expanded_comparison, which resumes saved checkpoints and '
                'rebuilds /tmp/m3_expanded_cache/pretrained_features.npy), then rerun this cell. '
                'After one successful run the features are saved in m3_plane_fusion/.')
        meta = json.loads(meta_path.read_text())
        if meta['encoder'] != 'ResNet18_IMAGENET1K_V1':
            raise ValueError('Unexpected encoder in feature cache')
        image_hash = meta['image_identity_sha256']
        lookup = {uid: i for i, uid in enumerate(meta['ids'])}
        ids = np.array(sorted(required_ids), dtype=str)
        absent = [uid for uid in ids if uid not in lookup]
        if absent:
            raise ValueError(f'{len(absent)} required studies are absent from the feature cache')
        flat = np.load(feature_path, mmap_mode='r')
        features = np.asarray(flat[[lookup[uid] for uid in ids]], dtype=np.float32).reshape(len(ids), 3, 512)
        np.savez_compressed(saved_path, ids=ids, features=features, image_identity_sha256=np.array(image_hash))
        source = 'extracted from /tmp/m3_expanded_cache/pretrained_features.npy'
    if image_hash != expected_hash:
        raise ValueError('Feature cache was built from different images than the expanded comparison')
    if not set(required_ids).issubset(set(ids)):
        raise ValueError('Saved plane features do not cover the required studies')
    if features.shape != (len(ids), 3, 512) or not np.isfinite(features).all():
        raise ValueError('Invalid plane features')
    return ids, features, image_hash, source


def run_plane_fusion(work=Path('/kaggle/working')):
    _require_notebook_definitions()
    plane_fusion_runtime_checks()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    work = Path(work)
    out = work / 'm3_plane_fusion'
    out.mkdir(parents=True, exist_ok=True)
    expanded = work / 'm3_expanded_comparison'
    completed = json.loads((expanded / 'completion.json').read_text())
    assert completed['status'] == 'complete' and completed['checkpoints_reloaded'] == 18

    manifest = pd.read_csv(work / 'rsna_labeled_manifest.csv', dtype={'StudyInstanceUID': str})
    split = pd.read_csv(work / 'rsna_expert_3fold_split.csv', dtype={'StudyInstanceUID': str})
    fold_ids = manifest[['StudyInstanceUID']].merge(split, on='StudyInstanceUID', validate='one_to_one').fold.to_numpy()
    y = manifest[TARGETS].to_numpy(dtype=np.float32)
    assert len(manifest) == 58 and np.isfinite(y).all() and set(fold_ids) == {0, 1, 2}
    frames = [pd.read_csv(expanded / f'fold_{f}_training_manifest_PRIVATE.csv', dtype={'StudyInstanceUID': str})
              for f in range(3)]
    for fold, frame in enumerate(frames):
        assert not frame.StudyInstanceUID.duplicated().any()
        assert set(frame.StudyInstanceUID).isdisjoint(manifest.loc[fold_ids == fold, 'StudyInstanceUID'])

    required = set(manifest.StudyInstanceUID).union(*(set(f.StudyInstanceUID) for f in frames))
    ids, features_np, image_hash, feature_source = load_plane_features(work, out, required)
    features = torch.from_numpy(features_np)
    row = {uid: i for i, uid in enumerate(ids)}
    expert_rows = np.array([row[uid] for uid in manifest.StudyInstanceUID])

    # Image-path verification: fresh encoding of the 58 expert MRI studies must
    # reproduce the cached features used for training and evaluation.
    with np.load(work / 'rsna_expert_multislice_224.npz', allow_pickle=False) as saved:
        expert_images, expert_labels = saved['images'], saved['labels'].astype(np.float32)
    assert expert_images.shape == (58, 3, 8, 224, 224) and expert_images.dtype == np.uint8
    assert np.array_equal(expert_labels, y)
    encoder_path = work / 'm3_slice_fusion/shared_frozen_encoder.pt'
    encoder = SharedFrozenEncoder(torch.load(encoder_path, map_location='cpu', weights_only=False)).to(DEVICE)
    with torch.no_grad():
        fresh = torch.cat([encoder(torch.from_numpy(expert_images[i:i + 4]).to(DEVICE)).cpu()
                           for i in range(0, 58, 4)])
    feature_difference = float((fresh - features[expert_rows]).abs().max())
    assert feature_difference < 5e-5, f'Cached features disagree with fresh MRI encoding: {feature_difference}'
    print(f'PASS: cached plane features reproduce fresh expert MRI encoding (max abs diff {feature_difference:.2g}).', flush=True)

    scenarios = plane_scenarios()
    protocol = {
        'experiment': 'Plane-level fusion ablation; slice pooling fixed to mean (retained Version 11 baseline).',
        'modes': PLANE_FUSION_MODES, 'seeds': PLANE_FUSION_SEEDS, 'epochs': PLANE_FUSION_EPOCHS,
        'batch_size': PLANE_FUSION_BATCH, 'optimizer': 'AdamW lr=.001 weight_decay=.0001',
        'inputs': 'Frozen ImageNet ResNet18; 8 slices mean-pooled per plane; 3 x 512 plane embeddings.',
        'concat': 'Concatenate planes -> 1536-64-12 head (feature-level fusion; Version 11 mean model).',
        'late': 'Per-plane 512-64-12 heads; mean of available planes\' logits (decision-level fusion).',
        'cross_plane_attention': 'LayerNorm(h + plane embedding); 64-d query/key softmax over available planes; '
                                 'h + gate * context, zero-initialized per-plane gate; same 1536-64-12 head.',
        'initialization': 'concat and attention load the identical Version 10/11 initial head; late uses seeded init.',
        'sampling': 'Exact Version 10 per-fold sample schedules (2 expert + 2 weak per batch).',
        'loss': 'Masked per-study BCE; source weights 1/.25; training-expert-only pos_weight clipped [1,5].',
        'selection': 'Fixed final epoch; no held-out tuning.',
        'primary_contrasts': 'Seed 42: late minus concat, attention minus concat; unadjusted for two contrasts.',
        'missing_planes': 'All 7 nonempty plane masks at inference; no retraining; absent planes excluded per mode.',
        'evaluation': '58 expert studies, study-disjoint 3-fold OOF; patient mapping unverified.',
        'paper_status': 'MRNet/CoPAS-inspired fusion choices; not reproductions of either system.',
        'image_identity_sha256': image_hash}
    protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    protocol['sha256'] = protocol_hash
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2))

    predictions, summaries, classwise, history, scenario_rows, gate_rows = {}, [], [], [], [], []
    for seed in PLANE_FUSION_SEEDS:
        for mode in PLANE_FUSION_MODES:
            scenario_oof = {name: np.full(y.shape, np.nan, dtype=np.float32) for name in scenarios}
            attention_oof = np.full((len(y), 3, 3), np.nan, dtype=np.float32)
            seen = np.zeros(len(y), dtype=np.int8)
            for fold, frame in enumerate(frames):
                validation = np.flatnonzero(fold_ids == fold)
                train_features = features[[row[uid] for uid in frame.StudyInstanceUID]]
                targets = frame[TARGETS].to_numpy(dtype=np.float32)
                source_weight = frame.loss_weight.to_numpy(dtype=np.float32)
                draws = np.load(expanded / f'sampling_seed{seed}_fold{fold}.npy')
                assert np.array_equal(draws, expanded_sampling_schedule(frame, seed + 100 * fold))
                assert np.all(frame.label_source.eq('expert').to_numpy()[draws].reshape(-1, 4).sum(1) == 2)
                expert_targets = frame.loc[frame.label_source.eq('expert'), TARGETS].to_numpy(dtype=np.float32)
                positive = expert_targets.sum(0)
                assert (positive > 0).all() and (positive < len(expert_targets)).all()
                pos_weight = torch.tensor(np.clip((len(expert_targets) - positive) / positive, 1, 5), device=DEVICE)
                # Recreate the Version 10/11 initial head and training RNG state.
                set_seed(seed + 100 * fold)
                initial = MatchedInputModel('resnet18_pretrained_frozen')
                head_state = copy.deepcopy(initial.head.state_dict())
                training_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                del initial
                model = PlaneFusionHead(mode).to(DEVICE)
                if mode != 'late':
                    model.head.load_state_dict(head_state)
                torch.set_rng_state(training_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state_all(cuda_rng)
                checkpoint = out / f'{mode}_seed{seed}_fold{fold}.pt'
                frame_hash = hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
                draw_hash = hashlib.sha256(draws.tobytes()).hexdigest()
                if checkpoint.exists():
                    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
                    assert (saved['protocol_hash'], saved['frame_hash'], saved['draw_hash']) == (protocol_hash, frame_hash, draw_hash)
                    model.load_state_dict(saved['state_dict'])
                    fit_history = saved['history']
                    print(f'Resumed {mode} seed={seed} fold={fold}', flush=True)
                else:
                    fit_history = []
                    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
                    for epoch in range(PLANE_FUSION_EPOCHS):
                        model.train()
                        schedule = draws[epoch]
                        loader = DataLoader(TensorDataset(train_features[schedule], torch.from_numpy(targets[schedule]),
                                                          torch.from_numpy(source_weight[schedule])),
                                            batch_size=PLANE_FUSION_BATCH, shuffle=False)
                        total, count, started = 0., 0, time.time()
                        for bx, by, bw in loader:
                            optimizer.zero_grad(set_to_none=True)
                            loss = masked_study_loss(model(bx.to(DEVICE)), by.to(DEVICE), bw.to(DEVICE), pos_weight)
                            if not torch.isfinite(loss):
                                raise RuntimeError('Nonfinite plane-fusion training loss')
                            loss.backward()
                            optimizer.step()
                            total += loss.item() * len(bx)
                            count += len(bx)
                        entry = {'mode': mode, 'seed': seed, 'fold': fold, 'epoch': epoch + 1,
                                 'loss': total / count, 'seconds': time.time() - started}
                        fit_history.append(entry)
                        print(json.dumps(entry), flush=True)
                    torch.save({'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                                'protocol_hash': protocol_hash, 'frame_hash': frame_hash, 'draw_hash': draw_hash,
                                'mode': mode, 'seed': seed, 'fold': fold, 'history': fit_history,
                                'shared_encoder': 'm3_slice_fusion/shared_frozen_encoder.pt'}, checkpoint)
                history.extend(fit_history)
                if mode == 'cross_plane_attention':
                    gate_rows.append({'seed': seed, 'fold': fold,
                                      **{f'gate_{p}': float(g) for p, g in zip(PLANE_NAMES, model.gate.detach().cpu())}})
                model.eval()
                held_out = features[expert_rows[validation]].to(DEVICE)
                with torch.no_grad():
                    for name, present in scenarios.items():
                        mask = torch.tensor([present], dtype=torch.bool, device=DEVICE).expand(len(validation), 3)
                        logits, weights = model(held_out, mask, return_attention=True)
                        scenario_oof[name][validation] = logits.sigmoid().cpu().numpy()
                        if name == 'all_planes' and weights is not None:
                            attention_oof[validation] = weights.cpu().numpy()
                seen[validation] += 1
                # Reload the checkpoint into a new head and replay one held-out
                # study through the actual MRI image path and frozen encoder.
                restored = PlaneFusionHead(mode).to(DEVICE)
                restored.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False)['state_dict'])
                restored.eval()
                with torch.no_grad():
                    image = torch.from_numpy(expert_images[validation[:1]]).to(DEVICE)
                    replay = restored(encoder(image)).sigmoid().cpu().numpy()[0]
                assert np.allclose(replay, scenario_oof['all_planes'][validation[0]], **REPLAY_TOLERANCE)
                print(f'PASS image-path checkpoint reload: {mode} seed={seed} fold={fold}', flush=True)
                del model, restored
            assert (seen == 1).all() and all(np.isfinite(p).all() for p in scenario_oof.values())
            oof = scenario_oof['all_planes']
            predictions[(mode, seed)] = oof
            detail = metrics(y, oof)
            detail.insert(0, 'seed', seed)
            detail.insert(0, 'mode', mode)
            classwise.append(detail)
            summaries.append({'mode': mode, 'seed': seed, 'macro_auc': detail.roc_auc.mean(),
                              'macro_ap': detail.average_precision.mean()})
            for name, p in scenario_oof.items():
                scenario_metrics = metrics(y, p)
                scenario_rows.append({'mode': mode, 'seed': seed, 'scenario': name,
                                      'macro_auc': scenario_metrics.roc_auc.mean(),
                                      'macro_ap': scenario_metrics.average_precision.mean()})
            private = pd.DataFrame(oof, columns=TARGETS)
            private.insert(0, 'fold', fold_ids)
            private.insert(0, 'StudyInstanceUID', manifest.StudyInstanceUID)
            private.to_csv(out / f'{mode}_seed{seed}_oof_PRIVATE.csv', index=False)
            if mode == 'cross_plane_attention':
                assert np.isfinite(attention_oof).all() and np.allclose(attention_oof.sum(-1), 1, atol=1e-5)
                np.savez_compressed(out / f'attention_seed{seed}_PRIVATE.npz', weights=attention_oof,
                                    study_ids=manifest.StudyInstanceUID.to_numpy(dtype=str), fold=fold_ids)
            pd.DataFrame(summaries).to_csv(out / 'summary_by_seed.csv', index=False)
            pd.DataFrame(history).to_csv(out / 'training_history.csv', index=False)

    pd.concat(classwise, ignore_index=True).to_csv(out / 'classwise_by_seed.csv', index=False)
    summary = pd.DataFrame(summaries).groupby('mode').agg(
        auc_mean=('macro_auc', 'mean'), auc_seed_sd=('macro_auc', 'std'),
        ap_mean=('macro_ap', 'mean'), ap_seed_sd=('macro_ap', 'std')).reindex(PLANE_FUSION_MODES)
    summary.insert(0, 'parameters', [parameter_count(mode) for mode in PLANE_FUSION_MODES])
    summary.to_csv(out / 'seed_summary.csv')

    # Paired study-bootstrap contrasts on the primary seed.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    contrasts = []
    control = predictions[('concat', PLANE_FUSION_PRIMARY_SEED)]
    for candidate in ['late', 'cross_plane_attention']:
        prediction = predictions[(candidate, PLANE_FUSION_PRIMARY_SEED)]
        lower, upper, valid = paired_macro_auc_bootstrap(y, prediction, control, rng)
        contrasts.append({'contrast': f'{candidate}_minus_concat', 'primary_seed': PLANE_FUSION_PRIMARY_SEED,
                          'macro_auc_delta': float(metrics(y, prediction).roc_auc.mean() - metrics(y, control).roc_auc.mean()),
                          'conditional_ci95_lower': lower, 'conditional_ci95_upper': upper, 'valid_draws': valid,
                          'status': 'Prespecified; two contrasts, not multiplicity adjusted',
                          'caveat': 'Conditional on fitted OOF models; retraining dependence and patient clustering not captured.'})
    contrasts = pd.DataFrame(contrasts)
    contrasts.to_csv(out / 'paired_primary_seed_intervals.csv', index=False)

    # Missing-plane behaviour of each fusion strategy (inference-time masks only).
    scenario_frame = pd.DataFrame(scenario_rows)
    full = scenario_frame[scenario_frame.scenario.eq('all_planes')].set_index(['mode', 'seed']).macro_auc
    scenario_frame['auc_delta_from_all'] = scenario_frame.macro_auc - full.loc[list(zip(scenario_frame['mode'], scenario_frame.seed))].to_numpy()
    scenario_frame.to_csv(out / 'missing_plane_by_mode_seed.csv', index=False)
    missing_summary = scenario_frame.groupby(['scenario', 'mode']).macro_auc.mean().unstack('mode')[PLANE_FUSION_MODES]
    missing_summary = missing_summary.reindex(list(scenarios))
    missing_summary.to_csv(out / 'missing_plane_summary.csv')

    # Does the concat control reproduce earlier runs? The reference is Version 10
    # (expanded comparison, frozen ResNet18): concat uses the identical cached
    # features, initial head and schedules, so it should match it exactly.
    # Version 11 (slice fusion, mean) re-encoded slice features in a separate
    # pass (agreement only required < 5e-5), so its training trajectory and
    # predictions differ slightly; that comparison is informational only.
    def max_difference(path):
        if not path.is_file():
            return None
        frame = pd.read_csv(path, dtype={'StudyInstanceUID': str})
        assert frame.StudyInstanceUID.tolist() == manifest.StudyInstanceUID.tolist()
        return float(np.abs(frame[TARGETS].to_numpy() - predictions[('concat', seed)]).max())

    replication = {'version10_expanded_resnet18': {}, 'version11_slice_mean_informational': {}}
    for seed in PLANE_FUSION_SEEDS:
        v10 = max_difference(expanded / f'resnet18_pretrained_frozen_seed{seed}_oof_PRIVATE.csv')
        v11 = max_difference(work / 'm3_slice_fusion' / f'mean_seed{seed}_oof_PRIVATE.csv')
        if v10 is not None:
            replication['version10_expanded_resnet18'][seed] = v10
        if v11 is not None:
            replication['version11_slice_mean_informational'][seed] = v11
    v10_values = list(replication['version10_expanded_resnet18'].values())
    replication['status'] = ('Version 10 OOF not available' if len(v10_values) != len(PLANE_FUSION_SEEDS) else
                             'reproduces Version 10' if max(v10_values) < 1e-5 else
                             'differs from Version 10; investigate before reporting')
    replication['note'] = ('Version 11 mean pooling used separately re-encoded slice features '
                           '(<5e-5 agreement), so small differences from it are expected.')
    replication_status = replication['status']
    gates = pd.DataFrame(gate_rows)
    gates.to_csv(out / 'attention_gates.csv', index=False)

    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].barh(summary.index, summary.auc_mean, xerr=summary.auc_seed_sd)
        axes[0].axvline(.5, color='grey', linestyle='--', linewidth=1)
        axes[0].set(xlabel='Macro AUROC (mean, SD across 3 seeds)', xlim=(0, 1), title='Plane fusion strategy, 58 expert studies')
        missing_summary.plot.barh(ax=axes[1])
        axes[1].axvline(.5, color='grey', linestyle='--', linewidth=1)
        axes[1].set(xlabel='Macro AUROC (mean across seeds)', xlim=(0, 1), title='Simulated missing planes by fusion strategy')
        fig.tight_layout()
        fig.savefig(out / 'plane_fusion_comparison.png', dpi=160)
        plt.close(fig)
    except ImportError:
        pass

    completion = {
        'status': 'complete', 'models': len(PLANE_FUSION_MODES), 'seeds': len(PLANE_FUSION_SEEDS), 'folds': 3,
        'checkpoints_reloaded_via_images': len(PLANE_FUSION_MODES) * len(PLANE_FUSION_SEEDS) * 3,
        'expert_evaluation_studies': len(y), 'missing_plane_scenarios': len(scenarios),
        'feature_source': feature_source, 'max_feature_difference_vs_fresh_encoding': feature_difference,
        'concat_replication': replication,
        'mean_abs_attention_gate': float(gates.filter(like='gate_').abs().to_numpy().mean()),
        'protocol_sha256': protocol_hash,
        'limits': ['Frozen 2D ImageNet encoder and eight sampled slices per plane; not a 3D model.',
                   'Not a reproduction of MRNet or CoPAS; fusion ideas only.',
                   'Only 58 expert evaluation studies; study-disjoint, patient mapping unverified.',
                   'Missing planes are simulated on complete studies; models were trained with all planes.']}
    (out / 'completion.json').write_text(json.dumps(completion, indent=2))
    print(summary.to_string(), flush=True)
    print(contrasts[['contrast', 'macro_auc_delta', 'conditional_ci95_lower', 'conditional_ci95_upper']].to_string(index=False), flush=True)
    print(missing_summary.round(4).to_string(), flush=True)
    print(f'Concat control replication: {replication_status}; {json.dumps(replication)}', flush=True)
    return summary, contrasts, missing_summary


def verify_plane_fusion_outputs(work=Path('/kaggle/working')):
    """Final output check; run after run_plane_fusion()."""
    out = Path(work) / 'm3_plane_fusion'
    completion = json.loads((out / 'completion.json').read_text())
    n = len(PLANE_FUSION_MODES) * len(PLANE_FUSION_SEEDS)
    assert completion['status'] == 'complete' and completion['checkpoints_reloaded_via_images'] == 3 * n
    assert len(list(out.glob('*_seed*_fold*.pt'))) == 3 * n
    assert len(pd.read_csv(out / 'summary_by_seed.csv')) == n
    assert len(pd.read_csv(out / 'classwise_by_seed.csv')) == 12 * n
    assert len(pd.read_csv(out / 'missing_plane_by_mode_seed.csv')) == 7 * n
    intervals = pd.read_csv(out / 'paired_primary_seed_intervals.csv')
    assert len(intervals) == 2 and (intervals.valid_draws == 1000).all()
    manifest = pd.read_csv(Path(work) / 'rsna_labeled_manifest.csv', dtype={'StudyInstanceUID': str})
    for mode in PLANE_FUSION_MODES:
        for seed in PLANE_FUSION_SEEDS:
            frame = pd.read_csv(out / f'{mode}_seed{seed}_oof_PRIVATE.csv', dtype={'StudyInstanceUID': str})
            assert frame.StudyInstanceUID.tolist() == manifest.StudyInstanceUID.tolist()
            assert np.isfinite(frame.drop(columns=['StudyInstanceUID', 'fold']).to_numpy()).all()
    receipt = {name: hashlib.sha256((out / name).read_bytes()).hexdigest()
               for name in ['completion.json', 'protocol.json', 'seed_summary.csv', 'paired_primary_seed_intervals.csv',
                            'missing_plane_summary.csv', 'classwise_by_seed.csv']}
    (out / 'final_audit.json').write_text(json.dumps({'status': 'PASS', 'file_sha256': receipt}, indent=2))
    print('PASS: plane-fusion outputs verified; concat replication:', completion['concat_replication']['status'], flush=True)
