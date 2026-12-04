"""MRNet-style baseline (Bien et al., PLOS Medicine 2018) on the project's RSNA protocol.

Closes the M2 "MRNet baseline reproduction & measurement" item (slide 17) as an
architectural re-implementation. The original MRNet dataset is not used, so this
is NOT a reproduction of the published results.

Faithful to MRNet:
* One ImageNet-pretrained AlexNet per plane (sagittal, coronal, axial), fully fine-tuned.
* Per slice: AlexNet convolutional features -> global average pooling (256-d);
  across slices: element-wise max pooling; then a linear classifier.
* Adam, learning rate 1e-5, weight decay 0.01 (MRNet reference implementation).
* The three plane predictions are combined per target by logistic regression.

Matched to this project instead (documented deviations):
* RSNA 12-target multi-label output per plane model, not one model per task.
* Eight sampled slices per plane at 224 px from the existing cache, not full
  series at 256 px; ImageNet normalization as in all other M3 arms; no augmentation.
* Exact Version 10 fold manifests and per-fold sample schedules (2 expert + 2
  weak studies per batch), masked weak/expert loss, training-expert class
  weights, four fixed epochs, seeds 42/43/44, 58 expert held-out studies.
* Logistic regression is fitted on outer-training expert studies only, using the
  trained plane models' (in-sample) probabilities; held-out labels are never used.

Run on Kaggle (GPU, Internet on) after plane_fusion_kaggle_setup.py, which
restores the artifacts, rebuilds /tmp/m3_expanded_cache and defines TARGETS,
DEVICE, set_seed, MatchedInputModel, metrics, masked_study_loss,
expanded_sampling_schedule and ExpandedCachedDataset.
"""
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

MRNET_PLANES = ['Sagittal', 'Coronal', 'Axial']
MRNET_SEEDS = [42, 43, 44]
MRNET_EPOCHS = 4
MRNET_BATCH = 4
MRNET_LR = 1e-5
MRNET_WEIGHT_DECAY = 1e-2
MRNET_PRIMARY_SEED = 42
BOOTSTRAP_SEED = 20261121
REPLAY_TOLERANCE = dict(atol=5e-5, rtol=1e-4)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def alexnet_features(pretrained=True):
    from torchvision.models import alexnet, AlexNet_Weights
    weights = AlexNet_Weights.IMAGENET1K_V1 if pretrained else None
    return alexnet(weights=weights).features


class MRNetPlane(nn.Module):
    """One plane's MRNet: AlexNet features -> spatial GAP -> max over slices -> linear.

    Input: uint8 [batch, slices, H, W] for a single plane. `features` may be
    injected for testing; by default it is the ImageNet AlexNet feature extractor.
    """

    def __init__(self, num_targets=12, features=None, pretrained=True, chunk_size=32):
        super().__init__()
        self.features = alexnet_features(pretrained) if features is None else features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(256, num_targets)
        self.chunk_size = chunk_size
        self.register_buffer('mean', torch.tensor(IMAGENET_MEAN).reshape(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(IMAGENET_STD).reshape(1, 3, 1, 1))

    def slice_embeddings(self, x):
        if x.dtype != torch.uint8 or x.ndim != 4:
            raise ValueError('Expected uint8 [batch, slices, height, width] for one plane')
        batch, slices = x.shape[:2]
        parts = []
        for part in x.reshape(batch * slices, 1, *x.shape[2:]).split(self.chunk_size):
            rgb = part.float().div(255).repeat(1, 3, 1, 1)
            parts.append(self.pool(self.features((rgb - self.mean) / self.std)).flatten(1))
        embeddings = torch.cat(parts)
        if embeddings.shape[1] != 256:
            raise ValueError('Feature extractor must produce 256 channels, as AlexNet does')
        return embeddings.reshape(batch, slices, 256)

    def forward(self, x):
        return self.classifier(self.slice_embeddings(x).amax(1))


def fit_plane_combiner(plane_probabilities, labels):
    """Per-target logistic regression over the three plane probabilities (MRNet).

    plane_probabilities: [n, 3, targets]; labels: [n, targets] with both classes per target.
    Returns one fitted model per target.
    """
    if plane_probabilities.ndim != 3 or plane_probabilities.shape[1] != 3:
        raise ValueError('Expected [studies, 3 planes, targets] probabilities')
    models = []
    for j in range(labels.shape[1]):
        if len(np.unique(labels[:, j])) != 2:
            raise ValueError(f'Target {j} lacks a class among training experts')
        model = LogisticRegression(C=1.0, max_iter=1000)
        model.fit(plane_probabilities[:, :, j], labels[:, j])
        models.append(model)
    return models


def apply_plane_combiner(models, plane_probabilities):
    return np.stack([model.predict_proba(plane_probabilities[:, :, j])[:, 1]
                     for j, model in enumerate(models)], axis=1).astype(np.float32)


def paired_macro_auc_bootstrap(y, candidate, control, rng, draws=1000, max_attempts=10000):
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


def mrnet_runtime_checks(features_factory=None):
    """Synthetic checks; features_factory lets local tests avoid torchvision."""
    factory = features_factory or (lambda: alexnet_features(pretrained=False))
    torch.manual_seed(3)
    model = MRNetPlane(features=factory()).eval()
    x = torch.randint(0, 256, (2, 8, 64, 64), dtype=torch.uint8)
    with torch.no_grad():
        logits = model(x)
        shuffled = model(x[:, torch.randperm(8)])
        embeddings = model.slice_embeddings(x)
    assert logits.shape == (2, 12) and torch.isfinite(logits).all()
    assert torch.allclose(logits, shuffled, atol=1e-5), 'Max over slices must ignore slice order'
    assert torch.allclose(logits, model.classifier(embeddings.amax(1)), atol=1e-6)
    try:
        model(x.float())
    except ValueError:
        pass
    else:
        raise AssertionError('Non-uint8 input accepted')
    model.train()
    model(x).sum().backward()
    assert all(p.grad is not None for p in model.features.parameters()), 'Backbone must be fine-tuned'
    rng = np.random.default_rng(0)
    labels = (rng.random((40, 2)) > .5).astype(float)
    probabilities = rng.random((40, 3, 2))
    probabilities[:, 1, :] = labels * .8 + .1  # coronal is perfectly informative
    combiner = fit_plane_combiner(probabilities, labels)
    combined = apply_plane_combiner(combiner, probabilities)
    assert all(roc_auc_score(labels[:, j], combined[:, j]) == 1 for j in range(2))
    assert all(np.argmax(np.abs(m.coef_[0])) == 1 for m in combiner)
    print('PASS: MRNet slice max pooling, full fine-tuning, uint8 input guard, '
          'per-target logistic plane combination.', flush=True)


# ---------------------------------------------------------------------------
# Kaggle experiment. Uses notebook definitions listed in the module docstring.
# ---------------------------------------------------------------------------

def _require_notebook_definitions():
    needed = ['TARGETS', 'DEVICE', 'set_seed', 'MatchedInputModel', 'metrics',
              'masked_study_loss', 'expanded_sampling_schedule', 'ExpandedCachedDataset']
    missing = [name for name in needed if name not in globals()]
    if missing:
        raise NameError(f'Run plane_fusion_kaggle_setup.py first; missing {missing}. '
                        'Paste this file into a notebook cell rather than importing it.')


def _plane_probabilities(models, images, indices):
    """[len(indices), 3, targets] probabilities from the three plane models."""
    outputs = []
    with torch.no_grad():
        for start in range(0, len(indices), 4):
            x = torch.from_numpy(np.array(images[indices[start:start + 4]], copy=True)).to(DEVICE)
            outputs.append(torch.stack([models[p](x[:, p]).sigmoid() for p in range(3)], 1).cpu().numpy())
    return np.concatenate(outputs)


def _latency_ms(function, x, warmup=10, repeats=30):
    with torch.no_grad():
        for _ in range(warmup):
            function(x)
        timings = []
        for _ in range(repeats):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            started = time.perf_counter()
            function(x)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            timings.append((time.perf_counter() - started) * 1000)
    return float(np.median(timings)), float(np.percentile(timings, 95))


def run_mrnet_baseline(work=Path('/kaggle/working'), cache=Path('/tmp/m3_expanded_cache')):
    _require_notebook_definitions()
    mrnet_runtime_checks()
    work, cache = Path(work), Path(cache)
    out = work / 'm3_mrnet_baseline'
    out.mkdir(parents=True, exist_ok=True)
    expanded = work / 'm3_expanded_comparison'
    completed = json.loads((expanded / 'completion.json').read_text())
    assert completed['status'] == 'complete' and completed['checkpoints_reloaded'] == 18

    manifest = pd.read_csv(work / 'rsna_labeled_manifest.csv', dtype={'StudyInstanceUID': str})
    split = pd.read_csv(work / 'rsna_expert_3fold_split.csv', dtype={'StudyInstanceUID': str})
    fold_ids = manifest[['StudyInstanceUID']].merge(split, on='StudyInstanceUID', validate='one_to_one').fold.to_numpy()
    y = manifest[TARGETS].to_numpy(dtype=np.float32)
    assert len(manifest) == 58 and np.isfinite(y).all()
    frames = [pd.read_csv(expanded / f'fold_{f}_training_manifest_PRIVATE.csv', dtype={'StudyInstanceUID': str})
              for f in range(3)]
    for fold, frame in enumerate(frames):
        assert set(frame.StudyInstanceUID).isdisjoint(manifest.loc[fold_ids == fold, 'StudyInstanceUID'])

    # Image cache built by the expanded comparison (identity-checked).
    identity = json.loads((cache / 'pretrained_features_ids.json').read_text())
    image_hash = identity['image_identity_sha256']
    assert image_hash == json.loads((expanded / 'cache_provenance.json').read_text())['image_identity_sha256']
    ids = np.array(identity['ids'], dtype=str)
    image_map = {uid: i for i, uid in enumerate(ids)}
    images = np.load(cache / f'images_{image_hash[:12]}.npy', mmap_mode='r')
    done = np.load(cache / f'done_{image_hash[:12]}.npy')
    assert images.shape == (len(ids), 3, 8, 224, 224) and images.dtype == np.uint8
    required = set(manifest.StudyInstanceUID).union(*(set(f.StudyInstanceUID) for f in frames))
    assert all(done[image_map[uid]] == 1 for uid in required)
    expert_indices = np.array([image_map[uid] for uid in manifest.StudyInstanceUID])
    with np.load(work / 'rsna_expert_multislice_224.npz', allow_pickle=False) as saved:
        assert np.array_equal(saved['labels'].astype(np.float32), y)
        assert np.array_equal(saved['images'], images[expert_indices]), 'Expert cache and image cache differ'

    protocol = {
        'model': 'MRNet-style: per-plane ImageNet AlexNet features, spatial GAP, max over slices, linear; '
                 'per-target logistic regression over plane probabilities.',
        'reference': 'Bien et al., PLOS Medicine 15(11): e1002699, 2018',
        'optimizer': f'Adam lr={MRNET_LR} weight_decay={MRNET_WEIGHT_DECAY} (MRNet reference implementation)',
        'fine_tuning': 'Entire AlexNet feature extractor and classifier trained; separate model per plane.',
        'deviations': ['RSNA 12-target multi-label head per plane instead of one model per task.',
                       'Eight sampled slices per plane at 224 px; not full series at 256 px.',
                       'ImageNet normalization shared with other M3 arms; no augmentation.',
                       'Four fixed epochs with the project sampling schedule; not MRNet training length.',
                       'Logistic combiner fitted on outer-training expert studies (in-sample plane predictions).'],
        'seeds': MRNET_SEEDS, 'epochs': MRNET_EPOCHS, 'batch_size': MRNET_BATCH,
        'sampling': 'Exact Version 10 per-fold sample schedules (2 expert + 2 weak per batch).',
        'loss': 'Masked per-study BCE; source weights 1/.25; training-expert-only pos_weight clipped [1,5].',
        'selection': 'Fixed final epoch; no held-out tuning.',
        'evaluation': '58 expert studies, study-disjoint 3-fold OOF; patient mapping unverified.',
        'image_identity_sha256': image_hash}
    protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    protocol['sha256'] = protocol_hash
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2))

    variants = ['mrnet_logistic', 'mrnet_mean_probability'] + [f'mrnet_{p.lower()}_only' for p in MRNET_PLANES]
    predictions, summaries, classwise, history, combiner_rows = {}, [], [], [], []
    for seed in MRNET_SEEDS:
        oof = {name: np.full(y.shape, np.nan, dtype=np.float32) for name in variants}
        seen = np.zeros(len(y), dtype=np.int8)
        for fold, frame in enumerate(frames):
            validation = np.flatnonzero(fold_ids == fold)
            train_index = np.array([image_map[uid] for uid in frame.StudyInstanceUID])
            targets = frame[TARGETS].to_numpy(dtype=np.float32)
            weights = frame.loss_weight.to_numpy(dtype=np.float32)
            schedule = np.load(expanded / f'sampling_seed{seed}_fold{fold}.npy')
            assert np.array_equal(schedule, expanded_sampling_schedule(frame, seed + 100 * fold))
            is_expert = frame.label_source.eq('expert').to_numpy()
            expert_targets = targets[is_expert]
            positive = expert_targets.sum(0)
            assert (positive > 0).all() and (positive < len(expert_targets)).all()
            pos_weight = torch.tensor(np.clip((len(expert_targets) - positive) / positive, 1, 5), device=DEVICE)
            set_seed(seed + 100 * fold)
            models = [MRNetPlane(num_targets=len(TARGETS)).to(DEVICE) for _ in MRNET_PLANES]
            checkpoint = out / f'mrnet_seed{seed}_fold{fold}.pt'
            frame_hash = hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
            schedule_hash = hashlib.sha256(schedule.tobytes()).hexdigest()
            if checkpoint.is_file():
                saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
                assert (saved['protocol_hash'], saved['frame_hash'], saved['schedule_hash']) == (protocol_hash, frame_hash, schedule_hash)
                for model, state in zip(models, saved['plane_state_dicts']):
                    model.load_state_dict(state)
                fit_history = saved['history']
                print(f'Resumed MRNet seed={seed} fold={fold}', flush=True)
            else:
                optimizers = [torch.optim.Adam(m.parameters(), lr=MRNET_LR, weight_decay=MRNET_WEIGHT_DECAY) for m in models]
                fit_history = []
                for epoch in range(MRNET_EPOCHS):
                    for model in models:
                        model.train()
                    loader = DataLoader(ExpandedCachedDataset(images, train_index, targets, weights, schedule[epoch]),
                                        batch_size=MRNET_BATCH, shuffle=False, num_workers=2, pin_memory=True)
                    totals, count, started = np.zeros(3), 0, time.time()
                    for step, (bx, by, bw) in enumerate(loader):
                        bx, by, bw = bx.to(DEVICE), by.to(DEVICE), bw.to(DEVICE)
                        # One shared batch; each plane model is updated independently.
                        for p, (model, optimizer) in enumerate(zip(models, optimizers)):
                            optimizer.zero_grad(set_to_none=True)
                            loss = masked_study_loss(model(bx[:, p]), by, bw, pos_weight)
                            if not torch.isfinite(loss):
                                raise RuntimeError('Nonfinite MRNet training loss')
                            loss.backward()
                            optimizer.step()
                            totals[p] += loss.item() * len(bx)
                        count += len(bx)
                        if step % 250 == 0:
                            print(f'MRNet seed={seed} fold={fold} epoch={epoch + 1} step={step}/{len(loader)}', flush=True)
                    entry = {'seed': seed, 'fold': fold, 'epoch': epoch + 1, 'seconds': time.time() - started,
                             **{f'loss_{p.lower()}': totals[i] / count for i, p in enumerate(MRNET_PLANES)}}
                    fit_history.append(entry)
                    print(json.dumps(entry), flush=True)
                torch.save({'plane_state_dicts': [{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in models],
                            'protocol_hash': protocol_hash, 'frame_hash': frame_hash, 'schedule_hash': schedule_hash,
                            'seed': seed, 'fold': fold, 'history': fit_history}, checkpoint)
            history.extend(fit_history)
            for model in models:
                model.eval()
            # Combiner: fitted on outer-training expert studies only.
            train_expert_indices = train_index[is_expert]
            combiner = fit_plane_combiner(_plane_probabilities(models, images, train_expert_indices), expert_targets)
            for target, model in zip(TARGETS, combiner):
                combiner_rows.append({'seed': seed, 'fold': fold, 'target': target, 'intercept': float(model.intercept_[0]),
                                      **{f'coef_{p.lower()}': float(c) for p, c in zip(MRNET_PLANES, model.coef_[0])}})
            held_out = _plane_probabilities(models, images, expert_indices[validation])
            oof['mrnet_logistic'][validation] = apply_plane_combiner(combiner, held_out)
            oof['mrnet_mean_probability'][validation] = held_out.mean(1)
            for p, plane in enumerate(MRNET_PLANES):
                oof[f'mrnet_{plane.lower()}_only'][validation] = held_out[:, p]
            seen[validation] += 1
            # Reload the checkpoint into fresh models and replay one held-out study.
            restored = [MRNetPlane(num_targets=len(TARGETS), pretrained=False).to(DEVICE).eval() for _ in MRNET_PLANES]
            states = torch.load(checkpoint, map_location='cpu', weights_only=False)['plane_state_dicts']
            for model, state in zip(restored, states):
                model.load_state_dict(state)
            replay = _plane_probabilities(restored, images, expert_indices[validation[:1]])
            assert np.allclose(replay, held_out[:1], **REPLAY_TOLERANCE)
            print(f'PASS checkpoint reload: MRNet seed={seed} fold={fold}', flush=True)
            del models, restored
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        assert (seen == 1).all() and all(np.isfinite(p).all() for p in oof.values())
        for name, p in oof.items():
            predictions[(name, seed)] = p
            detail = metrics(y, p)
            detail.insert(0, 'seed', seed)
            detail.insert(0, 'variant', name)
            classwise.append(detail)
            summaries.append({'variant': name, 'seed': seed, 'macro_auc': detail.roc_auc.mean(),
                              'macro_ap': detail.average_precision.mean()})
            private = pd.DataFrame(p, columns=TARGETS)
            private.insert(0, 'fold', fold_ids)
            private.insert(0, 'StudyInstanceUID', manifest.StudyInstanceUID)
            private.to_csv(out / f'{name}_seed{seed}_oof_PRIVATE.csv', index=False)
        pd.DataFrame(summaries).to_csv(out / 'summary_by_seed.csv', index=False)
        pd.DataFrame(history).to_csv(out / 'training_history.csv', index=False)

    pd.concat(classwise, ignore_index=True).to_csv(out / 'classwise_by_seed.csv', index=False)
    pd.DataFrame(combiner_rows).to_csv(out / 'logistic_combiner_coefficients.csv', index=False)
    summary = pd.DataFrame(summaries).groupby('variant').agg(
        auc_mean=('macro_auc', 'mean'), auc_seed_sd=('macro_auc', 'std'),
        ap_mean=('macro_ap', 'mean'), ap_seed_sd=('macro_ap', 'std')).reindex(variants)
    summary.to_csv(out / 'seed_summary.csv')

    # Paired contrasts against the project's Version 10 arms on the primary seed.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    contrasts = []
    candidate = predictions[('mrnet_logistic', MRNET_PRIMARY_SEED)]
    for arm in ['resnet18_pretrained_frozen', 'cnn_scratch']:
        path = expanded / f'{arm}_seed{MRNET_PRIMARY_SEED}_oof_PRIVATE.csv'
        frame = pd.read_csv(path, dtype={'StudyInstanceUID': str})
        assert frame.StudyInstanceUID.tolist() == manifest.StudyInstanceUID.tolist()
        control = frame[TARGETS].to_numpy(dtype=np.float32)
        lower, upper, valid = paired_macro_auc_bootstrap(y, candidate, control, rng)
        contrasts.append({'contrast': f'mrnet_logistic_minus_{arm}', 'primary_seed': MRNET_PRIMARY_SEED,
                          'macro_auc_delta': float(metrics(y, candidate).roc_auc.mean() - metrics(y, control).roc_auc.mean()),
                          'conditional_ci95_lower': lower, 'conditional_ci95_upper': upper, 'valid_draws': valid,
                          'status': 'Prespecified; two contrasts, not multiplicity adjusted',
                          'caveat': 'Conditional on fitted OOF models; retraining dependence and patient clustering not captured.'})
    contrasts = pd.DataFrame(contrasts)
    contrasts.to_csv(out / 'paired_primary_seed_intervals.csv', index=False)

    # Same-session inference cost for one preprocessed study (GPU-resident uint8).
    efficiency = []
    x = torch.from_numpy(np.array(images[expert_indices[:1]], copy=True)).to(DEVICE)
    timing_models = [MRNetPlane(num_targets=len(TARGETS), pretrained=False).to(DEVICE).eval() for _ in MRNET_PLANES]
    mrnet_median, mrnet_p95 = _latency_ms(lambda v: [timing_models[p](v[:, p]) for p in range(3)], x)
    efficiency.append({'model': 'mrnet_style_alexnet_x3', 'parameters': sum(p.numel() for m in timing_models for p in m.parameters()),
                       'trainable_parameters': sum(p.numel() for m in timing_models for p in m.parameters()),
                       'median_ms_batch1': mrnet_median, 'p95_ms_batch1': mrnet_p95,
                       'note': 'Logistic combiner (36 coefficients + 12 intercepts) runs on CPU and is excluded.'})
    resnet = MatchedInputModel('resnet18_pretrained_frozen').to(DEVICE).eval()
    resnet_median, resnet_p95 = _latency_ms(resnet, x)
    efficiency.append({'model': 'resnet18_pretrained_frozen_concat', 'parameters': sum(p.numel() for p in resnet.parameters()),
                       'trainable_parameters': sum(p.numel() for p in resnet.head.parameters()),
                       'median_ms_batch1': resnet_median, 'p95_ms_batch1': resnet_p95,
                       'note': 'Timed in the same session for a like-for-like comparison.'})
    efficiency = pd.DataFrame(efficiency)
    efficiency.insert(0, 'device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')
    efficiency.to_csv(out / 'efficiency_same_session.csv', index=False)
    del timing_models, resnet

    completion = {'status': 'complete', 'seeds': len(MRNET_SEEDS), 'folds': 3, 'plane_models_per_fold': 3,
                  'checkpoints_reloaded': len(MRNET_SEEDS) * 3, 'expert_evaluation_studies': len(y),
                  'variants': variants, 'primary_variant': 'mrnet_logistic', 'protocol_sha256': protocol_hash,
                  'limits': ['Architectural re-implementation on RSNA data; not a reproduction of published MRNet results.',
                             'Eight sampled slices per plane and four epochs; MRNet used full series and longer training.',
                             'Only 58 expert evaluation studies; study-disjoint, patient mapping unverified.']}
    (out / 'completion.json').write_text(json.dumps(completion, indent=2))
    print(summary.to_string(), flush=True)
    print(contrasts[['contrast', 'macro_auc_delta', 'conditional_ci95_lower', 'conditional_ci95_upper']].to_string(index=False), flush=True)
    print(efficiency.to_string(index=False), flush=True)
    return summary, contrasts, efficiency


def verify_mrnet_outputs(work=Path('/kaggle/working')):
    out = Path(work) / 'm3_mrnet_baseline'
    completion = json.loads((out / 'completion.json').read_text())
    assert completion['status'] == 'complete' and completion['checkpoints_reloaded'] == 3 * len(MRNET_SEEDS)
    assert len(list(out.glob('mrnet_seed*_fold*.pt'))) == 3 * len(MRNET_SEEDS)
    variants = completion['variants']
    assert len(pd.read_csv(out / 'summary_by_seed.csv')) == len(variants) * len(MRNET_SEEDS)
    assert len(pd.read_csv(out / 'classwise_by_seed.csv')) == 12 * len(variants) * len(MRNET_SEEDS)
    assert len(pd.read_csv(out / 'logistic_combiner_coefficients.csv')) == 12 * 3 * len(MRNET_SEEDS)
    intervals = pd.read_csv(out / 'paired_primary_seed_intervals.csv')
    assert len(intervals) == 2 and (intervals.valid_draws == 1000).all()
    assert len(pd.read_csv(out / 'efficiency_same_session.csv')) == 2
    manifest = pd.read_csv(Path(work) / 'rsna_labeled_manifest.csv', dtype={'StudyInstanceUID': str})
    for name in variants:
        for seed in MRNET_SEEDS:
            frame = pd.read_csv(out / f'{name}_seed{seed}_oof_PRIVATE.csv', dtype={'StudyInstanceUID': str})
            assert frame.StudyInstanceUID.tolist() == manifest.StudyInstanceUID.tolist()
            assert np.isfinite(frame.drop(columns=['StudyInstanceUID', 'fold']).to_numpy()).all()
    receipt = {name: hashlib.sha256((out / name).read_bytes()).hexdigest()
               for name in ['completion.json', 'protocol.json', 'seed_summary.csv', 'paired_primary_seed_intervals.csv',
                            'classwise_by_seed.csv', 'efficiency_same_session.csv']}
    (out / 'final_audit.json').write_text(json.dumps({'status': 'PASS', 'file_sha256': receipt}, indent=2))
    print('PASS: MRNet baseline outputs verified.', flush=True)
