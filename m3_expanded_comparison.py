"""Expanded weak-supervision comparison; run after Module 1 Version 9 setup.

Both arms share fold-specific pools, deterministic sampling and expert-only OOF
evaluation. This is a separately budgeted experiment, not a data-only ablation
against the much shorter expert-only training runs.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

EXP_DEST = Path('/kaggle/working/m3_expanded_comparison')
EXP_DEST.mkdir(exist_ok=True)
EXP_TEMP = Path('/tmp/m3_expanded_cache')
EXP_TEMP.mkdir(exist_ok=True)
EXP_SEEDS = [42, 43, 44]
EXP_EPOCHS = 4
EXP_BATCH = 4
EXP_KINDS = ['cnn_scratch', 'resnet18_pretrained_frozen']


def masked_study_loss(logits, targets, sample_weights, pos_weight):
    """Each study contributes its mean observed-target loss, then source weight."""
    known = torch.isfinite(targets)
    if not known.any(1).all():
        raise ValueError('Every sampled study must have an observed target')
    safe_targets = torch.where(known, targets, torch.zeros_like(targets))
    losses = nn.functional.binary_cross_entropy_with_logits(
        logits, safe_targets, pos_weight=pos_weight, reduction='none')
    study_losses = (losses * known).sum(1) / known.sum(1)
    return (study_losses * sample_weights).sum() / sample_weights.sum()


def expanded_sampling_schedule(frame, seed, epochs=EXP_EPOCHS):
    """Two expert and two weak draws per batch; reused by both arms.

    Epoch size is rounded up to a full batch. The 1:.25 source weights assign
    20% of each batch's total source weight to weak supervision.
    """
    is_expert = frame.label_source.eq('expert').to_numpy()
    counts = np.array([is_expert.sum(), (~is_expert).sum()])
    if (counts == 0).any():
        raise ValueError('Expanded training needs both expert and weak studies')
    rng = np.random.default_rng(seed)
    batches = (len(frame) + EXP_BATCH - 1) // EXP_BATCH
    schedules = []
    for _ in range(epochs):
        expert_draws = rng.choice(np.flatnonzero(is_expert), size=(batches, 2), replace=True)
        weak_draws = rng.choice(np.flatnonzero(~is_expert), size=(batches, 2), replace=True)
        batch_draws = np.concatenate([expert_draws, weak_draws], axis=1)
        schedules.append(batch_draws.reshape(-1))
    return np.asarray(schedules)


def prepare_expanded_cache():
    root = Path('/kaggle/working/m3_report_labels/image_manifests')
    frames = [pd.read_csv(root / f'fold_{f}_image_training_manifest_PRIVATE.csv',
                         dtype={'StudyInstanceUID': str}) for f in range(3)]
    all_images = pd.concat(frames).drop_duplicates('StudyInstanceUID').sort_values('StudyInstanceUID').reset_index(drop=True)
    ids = all_images.StudyInstanceUID.to_numpy(dtype=str)
    mapping = {uid: i for i, uid in enumerate(ids)}
    expert_manifest = pd.read_csv('/kaggle/working/rsna_labeled_manifest.csv', dtype={'StudyInstanceUID': str})
    expert_lookup = {uid: i for i, uid in enumerate(expert_manifest.StudyInstanceUID)}
    with np.load('/kaggle/working/rsna_expert_multislice_224.npz', allow_pickle=False) as saved:
        expert_images = saved['images']
        expert_y = saved['labels'].astype(np.float32)
    assert np.array_equal(expert_y, expert_manifest[TARGETS].to_numpy(dtype=np.float32))
    # Identity includes the paths and series chosen, not weak labels used in fitting.
    identity_cols = ['StudyInstanceUID', *[f'{p}_Path' for p in DATA_PLANES]]
    identity = hashlib.sha256(all_images[identity_cols].to_csv(index=False).encode()).hexdigest()
    cache_path = EXP_TEMP / f'images_{identity[:12]}.npy'
    done_path = EXP_TEMP / f'done_{identity[:12]}.npy'
    mode = 'r+' if cache_path.is_file() and done_path.is_file() else 'w+'
    images = np.lib.format.open_memmap(cache_path, mode=mode, dtype=np.uint8,
                                      shape=(len(ids), 3, 8, 224, 224))
    done = np.load(done_path) if mode == 'r+' else np.zeros(len(ids), dtype=np.int8)
    failures = []
    dataset = ExpandedMRIDataset(all_images)

    def decode(index):
        uid = ids[index]
        if uid in expert_lookup:
            return index, expert_images[expert_lookup[uid]], None
        try:
            image, _, _ = dataset[index]
            return index, image.numpy(), None
        except Exception as exc:
            return index, None, type(exc).__name__

    pending = np.flatnonzero(done == 0).tolist()
    print(f'Image cache: {len(ids)} studies, {len(pending)} pending; no model fitting in this stage.', flush=True)
    started = time.time()
    with ThreadPoolExecutor(max_workers=4) as pool:
        # Bounded chunks avoid accumulating thousands of decoded studies in RAM.
        for start in range(0, len(pending), 32):
            for index, decoded, error in pool.map(decode, pending[start:start+32]):
                if error:
                    failures.append({'StudyInstanceUID': ids[index], 'reason': error})
                    done[index] = -1
                else:
                    images[index] = decoded
                    done[index] = 1
            images.flush()
            np.save(done_path, done)
            print(f'Image cache: {int((done != 0).sum())}/{len(ids)} checked; '
                  f'{int((done < 0).sum())} failed; {time.time()-started:.0f}s elapsed', flush=True)
    if any(done[mapping[uid]] != 1 for uid in expert_lookup):
        raise RuntimeError('An expert image is missing; evaluation cohort cannot change')
    # Resume-safe exclusion list; no error is silently treated as a negative label.
    failed_ids = ids[done < 0]
    pd.DataFrame({'StudyInstanceUID': failed_ids, 'reason': 'MRI pixel decoding or intensity validation failed'}).to_csv(
        EXP_DEST / 'weak_pixel_exclusions_PRIVATE.csv', index=False)
    filtered = [frame.loc[~frame.StudyInstanceUID.isin(failed_ids)].reset_index(drop=True) for frame in frames]
    for fold, frame in enumerate(filtered):
        frame.to_csv(EXP_DEST / f'fold_{fold}_training_manifest_PRIVATE.csv', index=False)
    (EXP_DEST / 'cache_provenance.json').write_text(json.dumps({
        'image_identity_sha256': identity, 'studies_checked': len(ids),
        'successfully_decoded': int((done == 1).sum()), 'failed_weak_studies': len(failed_ids),
        'cache': 'Temporary uint8 MRI cache; regenerated from versioned input manifests.',
        'expert_images': 'Original verified 224px cache; weak images use ExpandedMRIDataset.'}, indent=2))
    return images, ids, mapping, filtered, expert_manifest, expert_y


class ExpandedCachedDataset(Dataset):
    def __init__(self, images, image_indices, labels, weights, schedule=None):
        self.images, self.indices, self.labels, self.weights = images, image_indices, labels, weights
        self.schedule = np.arange(len(labels)) if schedule is None else np.asarray(schedule)

    def __len__(self):
        return len(self.schedule)

    def __getitem__(self, item):
        i = self.schedule[item]
        return (torch.from_numpy(np.array(self.images[self.indices[i]], copy=True)),
                torch.from_numpy(self.labels[i]), torch.tensor(self.weights[i], dtype=torch.float32))


def run_expanded_comparison():
    gc.collect()
    torch.cuda.empty_cache()
    images, ids, image_map, frames, expert_manifest, y = prepare_expanded_cache()
    split = pd.read_csv('/kaggle/working/rsna_expert_3fold_split.csv', dtype={'StudyInstanceUID': str})
    fold_ids = expert_manifest[['StudyInstanceUID']].merge(split, on='StudyInstanceUID', validate='one_to_one').fold.to_numpy()
    expert_indices = np.array([image_map[uid] for uid in expert_manifest.StudyInstanceUID])
    protocol = {'cohort': 'Fold-specific report weak labels plus outer-training experts; expert-only held-out evaluation.',
        'seeds': EXP_SEEDS, 'epochs': EXP_EPOCHS, 'batch_size': EXP_BATCH,
        'models': EXP_KINDS, 'sampling': 'Each batch: 2 uniform expert + 2 uniform weak draws with replacement; epoch size is training manifest length rounded up to 4.',
        'loss': 'Mean observed-target BCE per study; expert source weight 1, weak source weight .25.',
        'pos_weight': 'Negative/positive ratio from outer-training expert labels only, clipped [1,5].',
        'optimizer': 'AdamW lr=.001 weight_decay=.0001', 'selection': 'Fixed final epoch; no held-out checkpoint selection.',
        'inputs': 'Three planes, eight slices, 224px repeated grayscale RGB, ImageNet normalization, mean pooling.',
        'contrast': 'End-to-end CNN versus frozen pretrained ResNet18 plus trainable head.',
        'comparison_to_version7': 'Descriptive only: larger training pool and update budget both change.',
        'primary_seed': 42, 'threshold': .5, 'patient_mapping': 'Unverified; study-disjoint only.'}
    protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    protocol['sha256'] = protocol_hash
    (EXP_DEST / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    # Frozen representations are deterministic functions of images; no labels or
    # statistics are fit using validation images. Compute once for all folds/seeds.
    feature_path = EXP_TEMP / 'pretrained_features.npy'
    feature_meta = EXP_TEMP / 'pretrained_features_ids.json'
    feature_identity = {'ids': ids.tolist(), 'encoder': 'ResNet18_IMAGENET1K_V1',
        'image_identity_sha256': json.loads((EXP_DEST / 'cache_provenance.json').read_text())['image_identity_sha256'],
        'preprocessing': 'Module1_matched_224_ImageNet_meanstd_8slice_3plane_v1'}
    if feature_path.is_file() and feature_meta.is_file() and json.loads(feature_meta.read_text()) == feature_identity:
        features = torch.from_numpy(np.load(feature_path))
        print('Reused verified frozen feature cache.', flush=True)
    else:
        set_seed(42)
        encoder = MatchedInputModel('resnet18_pretrained_frozen').to(DEVICE).eval()
        features = torch.empty((len(ids), 1536), dtype=torch.float32)
        valid = set().union(*(set(frame.StudyInstanceUID) for frame in frames))
        valid.update(expert_manifest.StudyInstanceUID)
        with torch.no_grad():
            for start in range(0, len(ids), 4):
                index = np.array([i for i in range(start, min(start+4, len(ids))) if ids[i] in valid])
                if len(index):
                    bx = torch.from_numpy(np.array(images[index], copy=True)).to(DEVICE)
                    features[index] = encoder.encode(bx).cpu()
                if start % 100 == 0:
                    print(f'Frozen features: {min(start+4,len(ids))}/{len(ids)}', flush=True)
        np.save(feature_path, features.numpy())
        feature_meta.write_text(json.dumps(feature_identity))
        del encoder
    summaries, classwise, predictions, history = [], [], {}, []
    for seed in EXP_SEEDS:
        for kind in EXP_KINDS:
            oof = np.full(y.shape, np.nan, dtype=np.float32)
            seen = np.zeros(len(y), dtype=np.int8)
            for fold, frame in enumerate(frames):
                validation = np.flatnonzero(fold_ids == fold)
                assert set(frame.StudyInstanceUID).isdisjoint(expert_manifest.iloc[validation].StudyInstanceUID)
                train_index = np.array([image_map[uid] for uid in frame.StudyInstanceUID])
                targets = frame[TARGETS].to_numpy(dtype=np.float32)
                weights = frame.loss_weight.to_numpy(dtype=np.float32)
                schedule = expanded_sampling_schedule(frame, seed + 100*fold)
                schedule_hash = hashlib.sha256(schedule.tobytes()).hexdigest()
                np.save(EXP_DEST / f'sampling_seed{seed}_fold{fold}.npy', schedule)
                expert_train = frame.loc[frame.label_source.eq('expert'), TARGETS].to_numpy(dtype=np.float32)
                positive = expert_train.sum(0)
                negative = len(expert_train)-positive
                assert (positive > 0).all() and (negative > 0).all()
                pos_weight = torch.tensor(np.clip(negative/positive, 1, 5), device=DEVICE)
                checkpoint_path = EXP_DEST / f'{kind}_seed{seed}_fold{fold}.pt'
                set_seed(seed + 100*fold)
                network = MatchedInputModel(kind).to(DEVICE)
                # Resume completed fits only when the protocol and data match.
                frame_hash = hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
                if checkpoint_path.is_file():
                    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
                    assert saved['protocol_hash'] == protocol_hash and saved['frame_hash'] == frame_hash
                    assert saved['schedule_hash'] == schedule_hash
                    network.load_state_dict(saved['state_dict'])
                    history.extend(saved['history'])
                    print(f'Resumed completed {kind} seed={seed} fold={fold}', flush=True)
                else:
                    optimizer = torch.optim.AdamW((p for p in network.parameters() if p.requires_grad), lr=.001, weight_decay=.0001)
                    fit_history = []
                    for epoch in range(EXP_EPOCHS):
                        network.train()
                        if network.frozen:
                            # Features avoid repeated image encoder passes while
                            # the classifier receives the identical study order.
                            loader = DataLoader(torch.utils.data.TensorDataset(
                                features[train_index[schedule[epoch]]], torch.from_numpy(targets[schedule[epoch]]),
                                torch.from_numpy(weights[schedule[epoch]])), batch_size=EXP_BATCH, shuffle=False)
                        else:
                            loader = DataLoader(ExpandedCachedDataset(images, train_index, targets, weights, schedule[epoch]),
                                batch_size=EXP_BATCH, shuffle=False, num_workers=2, pin_memory=True)
                        total, count = 0., 0
                        started = time.time()
                        for step, (bx, by, bw) in enumerate(loader):
                            optimizer.zero_grad(set_to_none=True)
                            bx, by, bw = bx.to(DEVICE), by.to(DEVICE), bw.to(DEVICE)
                            logits = network.head(bx) if network.frozen else network(bx)
                            loss = masked_study_loss(logits, by, bw, pos_weight)
                            if not torch.isfinite(loss):
                                raise RuntimeError('Nonfinite expanded training loss')
                            loss.backward()
                            optimizer.step()
                            total += loss.item()*len(bx)
                            count += len(bx)
                            if step % 250 == 0:
                                print(f'{kind} seed={seed} fold={fold} epoch={epoch+1} step={step}/{len(loader)}', flush=True)
                        row = {'model': kind, 'seed': seed, 'fold': fold, 'epoch': epoch+1,
                               'loss': total/count, 'seconds': time.time()-started, 'draws': count}
                        history.append(row)
                        fit_history.append(row)
                        print(json.dumps(row), flush=True)
                    torch.save({'state_dict': {k:v.detach().cpu() for k,v in network.state_dict().items()},
                                'protocol_hash': protocol_hash, 'frame_hash': frame_hash,
                                'schedule_hash': schedule_hash, 'history': fit_history,
                                'model': kind, 'seed': seed, 'fold': fold}, checkpoint_path)
                network.eval()
                with torch.no_grad():
                    if network.frozen:
                        prob = network.head(features[expert_indices[validation]].to(DEVICE)).sigmoid().cpu().numpy()
                    else:
                        prob = np.concatenate([network(torch.from_numpy(np.array(images[expert_indices[chunk]], copy=True)).to(DEVICE))
                            .sigmoid().cpu().numpy() for chunk in np.array_split(validation, (len(validation)+3)//4)])
                oof[validation], seen[validation] = prob, seen[validation]+1
                # Reload into an independently instantiated model and exercise
                # the full image path, including the frozen encoder.
                restored = MatchedInputModel(kind).to(DEVICE)
                restored.load_state_dict(torch.load(checkpoint_path, map_location='cpu', weights_only=False)['state_dict'])
                restored.eval()
                with torch.no_grad():
                    replay = restored(torch.from_numpy(np.array(images[expert_indices[validation[:1]]], copy=True)).to(DEVICE)).sigmoid().cpu().numpy()[0]
                assert np.allclose(replay, prob[0], atol=2e-5, rtol=1e-4)
                print(f'PASS checkpoint reload: {kind} seed={seed} fold={fold}', flush=True)
                del network, restored
            assert (seen == 1).all() and np.isfinite(oof).all()
            predictions[(kind, seed)] = oof
            detail = metrics(y, oof)
            detail.insert(0, 'seed', seed)
            detail.insert(0, 'model', kind)
            classwise.append(detail)
            summaries.append({'model': kind, 'seed': seed, 'macro_auc': detail.roc_auc.mean(), 'macro_ap': detail.average_precision.mean()})
            private = pd.DataFrame(oof, columns=TARGETS)
            private.insert(0, 'fold', fold_ids)
            private.insert(0, 'StudyInstanceUID', expert_manifest.StudyInstanceUID)
            private.to_csv(EXP_DEST / f'{kind}_seed{seed}_oof_PRIVATE.csv', index=False)
            pd.DataFrame(summaries).to_csv(EXP_DEST / 'summary_by_seed.csv', index=False)
            pd.DataFrame(history).to_csv(EXP_DEST / 'training_history.csv', index=False)
    pd.concat(classwise, ignore_index=True).to_csv(EXP_DEST / 'classwise_by_seed.csv', index=False)
    a, b = predictions[('cnn_scratch',42)], predictions[('resnet18_pretrained_frozen',42)]
    rng = np.random.default_rng(20261121)
    deltas = []
    for _ in range(10000):
        index = rng.integers(0, len(y), len(y))
        if np.any(y[index].sum(0) == 0) or np.any(y[index].sum(0) == len(index)):
            continue
        deltas.append(float(metrics(y[index], b[index]).roc_auc.mean()-metrics(y[index], a[index]).roc_auc.mean()))
        if len(deltas) == 1000:
            break
    assert len(deltas) == 1000
    lower, upper = np.percentile(deltas,[2.5,97.5])
    contrast = {'contrast': 'expanded_pretrained_minus_expanded_cnn', 'primary_seed': 42,
        'macro_auc_delta': float(metrics(y,b).roc_auc.mean()-metrics(y,a).roc_auc.mean()),
        'conditional_ci95_lower': float(lower), 'conditional_ci95_upper': float(upper),
        'caveat': 'Conditional on fitted OOF models; ignores retraining dependence and unverified patient clustering.'}
    pd.DataFrame([contrast]).to_csv(EXP_DEST / 'paired_primary_seed_intervals.csv', index=False)
    counts = [{'fold': fold, 'expert_train': int(frame.label_source.eq('expert').sum()),
               'weak_train': int(frame.label_source.eq('report_weak').sum())} for fold,frame in enumerate(frames)]
    pd.DataFrame(counts).to_csv(EXP_DEST / 'actual_training_cohorts.csv', index=False)
    print(pd.DataFrame(summaries).to_string(index=False))
    print(json.dumps(contrast, indent=2))
    (EXP_DEST / 'completion.json').write_text(json.dumps({'status': 'complete', 'models': 2, 'seeds': 3, 'folds': 3,
        'checkpoints_reloaded': 18, 'expert_evaluation_studies': len(y), 'training_cohorts': counts,
        'limits': ['Weak supervision is not new expert ground truth.', 'Unsupported targets remain excluded.',
                   'Comparison with expert-only scores is descriptive because update budgets differ.']}, indent=2))
    return pd.DataFrame(summaries), contrast
