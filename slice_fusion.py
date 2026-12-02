"""Matched mean/max/gated-attention slice fusion on Module 1 Version 10 inputs.

Gated attention follows the aggregation idea of Ilse et al. (ICML 2018), adapted
to eight MRI slice embeddings within each plane. Max pooling is MRNet-inspired;
this is not a reproduction of MRNet, CoPAS, or KAMRNet.
"""
from pathlib import Path
import copy
import gc
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score

FUSION_DIR = Path('/kaggle/working/m3_slice_fusion')
FUSION_DIR.mkdir(exist_ok=True)
FUSION_MODES = ['mean', 'max', 'gated_attention']
FUSION_SEEDS = [42, 43, 44]
FUSION_EPOCHS = 4


class SliceFusionHead(nn.Module):
    def __init__(self, mode, num_targets=12, feature_dim=512, hidden=64):
        super().__init__()
        if mode not in FUSION_MODES:
            raise ValueError('Unknown fusion mode')
        self.mode, self.feature_dim = mode, feature_dim
        if mode == 'gated_attention':
            self.attention_v = nn.Linear(feature_dim, hidden)
            self.attention_u = nn.Linear(feature_dim, hidden)
            self.attention_w = nn.Linear(hidden, 1, bias=False)
            # All slices initially have identical scores: starts as mean pooling.
            nn.init.zeros_(self.attention_w.weight)
        self.head = nn.Sequential(nn.Linear(3*feature_dim, 64), nn.SiLU(),
                                  nn.Dropout(.25), nn.Linear(64, num_targets))

    def pool(self, h, mask=None):
        if h.ndim != 4 or h.shape[1] != 3 or h.shape[-1] != self.feature_dim:
            raise ValueError('Expected [batch, 3 planes, slices, feature_dim]')
        if not torch.isfinite(h).all():
            raise ValueError('Nonfinite slice features')
        if mask is None:
            mask = torch.ones(h.shape[:-1], dtype=torch.bool, device=h.device)
        if mask.shape != h.shape[:-1] or mask.dtype != torch.bool or not mask.any(-1).all():
            raise ValueError('Boolean mask needs at least one valid slice per plane')
        if self.mode == 'max':
            return h.masked_fill(~mask[..., None], -torch.inf).amax(2), None
        if self.mode == 'mean':
            weights = mask.to(h.dtype)/mask.sum(-1, keepdim=True)
            pooled = h.mean(2) if mask.all() else (h*weights[..., None]).sum(2)
            return pooled, weights
        scores = self.attention_w(torch.tanh(self.attention_v(h))*torch.sigmoid(self.attention_u(h))).squeeze(-1)
        weights = torch.softmax(scores.masked_fill(~mask, -torch.inf), dim=2)
        return (h*weights[..., None]).sum(2), weights

    def forward(self, h, mask=None, return_attention=False):
        pooled, weights = self.pool(h, mask)
        logits = self.head(pooled.flatten(1))
        return (logits, weights) if return_attention else logits


def fusion_runtime_checks():
    torch.manual_seed(101)
    h = torch.randn(2, 3, 8, 512)
    mean = SliceFusionHead('mean').eval()
    attention = SliceFusionHead('gated_attention').eval()
    attention.head.load_state_dict(mean.head.state_dict())
    assert torch.allclose(mean(h), attention(h), atol=2e-6)
    _, weights = attention(h, return_attention=True)
    assert torch.allclose(weights.sum(2), torch.ones(2,3))
    assert torch.allclose(weights, torch.full_like(weights, 1/8))
    permutation = torch.randperm(8)
    # A learned nonuniform attention head must also be permutation invariant.
    nn.init.normal_(attention.attention_w.weight, std=.1)
    assert torch.allclose(attention(h), attention(h[:,:,permutation]), atol=2e-6)
    mask = torch.ones(2,3,8,dtype=torch.bool)
    mask[:,:,7] = False
    changed = h.clone()
    changed[:,:,7] = 1000
    for mode in FUSION_MODES:
        module = SliceFusionHead(mode).eval()
        assert torch.allclose(module(h,mask),module(changed,mask),atol=2e-6)
        try:
            module(h,torch.zeros_like(mask))
        except ValueError:
            pass
        else:
            raise AssertionError('An empty plane must be rejected')
    h.requires_grad_()
    attention(h).sum().backward()
    assert torch.isfinite(h.grad).all() and attention.attention_w.weight.grad.abs().sum() > 0
    print('PASS: uniform-start equivalence, normalized weights, permutation invariance, '
          'masked-slice exclusion, empty-plane rejection, finite gradients.', flush=True)


def encode_slice_embeddings(base, images):
    if images.dtype != torch.uint8 or images.shape[1:] != (3,8,224,224):
        raise ValueError('Expected original uint8 [N,3,8,224,224] MRI input')
    parts = []
    for x in images.reshape(-1,1,224,224).split(16):
        rgb = x.float().div(255).repeat(1,3,1,1)
        parts.append(base.encoder((rgb-base.mean)/base.std))
    return torch.cat(parts).reshape(len(images),3,8,512)


def load_fusion_inputs():
    previous = Path('/kaggle/working/m3_expanded_comparison')
    temporary = Path('/tmp/m3_expanded_cache')
    completed = json.loads((previous/'completion.json').read_text())
    assert completed['status'] == 'complete' and completed['checkpoints_reloaded'] == 18
    identity = json.loads((temporary/'pretrained_features_ids.json').read_text())
    ids = np.array(identity['ids'], dtype=str)
    image_hash = identity['image_identity_sha256']
    images = np.load(temporary/f'images_{image_hash[:12]}.npy',mmap_mode='r')
    done = np.load(temporary/f'done_{image_hash[:12]}.npy')
    assert images.shape == (len(ids),3,8,224,224) and images.dtype == np.uint8
    id_map = {uid:i for i,uid in enumerate(ids)}
    assert len(id_map) == len(ids)
    frames = [pd.read_csv(previous/f'fold_{f}_training_manifest_PRIVATE.csv',dtype={'StudyInstanceUID':str}) for f in range(3)]
    manifest = pd.read_csv('/kaggle/working/rsna_labeled_manifest.csv',dtype={'StudyInstanceUID':str})
    split = pd.read_csv('/kaggle/working/rsna_expert_3fold_split.csv',dtype={'StudyInstanceUID':str})
    fold_ids = manifest[['StudyInstanceUID']].merge(split,on='StudyInstanceUID',validate='one_to_one').fold.to_numpy()
    y = manifest[TARGETS].to_numpy(dtype=np.float32)
    required = set(manifest.StudyInstanceUID).union(*(set(frame.StudyInstanceUID) for frame in frames))
    required_indices = np.array([id_map[uid] for uid in sorted(required)])
    assert (done[required_indices] == 1).all()
    assert np.isfinite(y).all()
    for fold, frame in enumerate(frames):
        assert set(frame.StudyInstanceUID).isdisjoint(manifest.loc[fold_ids == fold,'StudyInstanceUID'])
        assert not frame.StudyInstanceUID.duplicated().any()
    return images, ids, id_map, image_hash, required_indices, frames, manifest, fold_ids, y


def prepare_slice_features(images, ids, image_hash, required_indices):
    temporary = Path('/tmp/m3_expanded_cache')
    path = temporary/f'slice_features_{image_hash[:12]}.npy'
    meta_path = path.with_suffix('.json')
    metadata = {'ids':ids.tolist(),'image_identity_sha256':image_hash,
                'encoder':'ResNet18_IMAGENET1K_V1','shape':[len(ids),3,8,512],
                'normalization':'Original Module1 repeated grayscale RGB + ImageNet mean/std'}
    set_seed(42)
    base = MatchedInputModel('resnet18_pretrained_frozen').to(DEVICE).eval()
    encoder_path = FUSION_DIR/'shared_frozen_encoder.pt'
    if not encoder_path.exists():
        torch.save({'encoder':{k:v.detach().cpu() for k,v in base.encoder.state_dict().items()},
                    'mean':base.mean.cpu(),'std':base.std.cpu(),'metadata':metadata},encoder_path)
    # Exercise the shared encoder serialization before using it for verification.
    saved_encoder = torch.load(encoder_path,map_location='cpu',weights_only=False)
    assert saved_encoder['metadata'] == metadata
    base.encoder.load_state_dict(saved_encoder['encoder'])
    if path.exists() and meta_path.exists() and json.loads(meta_path.read_text()) == metadata:
        features = torch.from_numpy(np.load(path))
        print('Reused per-slice feature cache.',flush=True)
    else:
        features = torch.zeros((len(ids),3,8,512),dtype=torch.float32)
        started = time.time()
        with torch.no_grad():
            for offset in range(0,len(required_indices),4):
                index = required_indices[offset:offset+4]
                x = torch.from_numpy(np.array(images[index],copy=True)).to(DEVICE)
                features[index] = encode_slice_embeddings(base,x).cpu()
                if offset % 100 == 0:
                    print(f'Slice features: {min(offset+4,len(required_indices))}/{len(required_indices)}; '
                          f'{time.time()-started:.0f}s',flush=True)
        assert torch.isfinite(features[required_indices]).all()
        np.save(path,features.numpy())
        meta_path.write_text(json.dumps(metadata))
    # Mean reduction must recover the features used by Version 10.
    old = np.load(temporary/'pretrained_features.npy',mmap_mode='r')
    difference = float(np.max(np.abs(features[required_indices].mean(2).flatten(1).numpy()-old[required_indices])))
    assert difference < 5e-5, f'New slice encoder disagrees with Version 10: {difference}'
    print(f'PASS: per-slice means recover Version 10 frozen features (max abs difference {difference:.2g}).',flush=True)
    (FUSION_DIR/'feature_verification.json').write_text(json.dumps({'max_abs_difference_from_previous_means':difference,
        'shared_encoder_reloaded':True,'required_studies':len(required_indices),'image_identity_sha256':image_hash},indent=2))
    return features, base


def run_slice_fusion():
    fusion_runtime_checks()
    gc.collect()
    torch.cuda.empty_cache()
    images, ids, image_map, image_hash, required, frames, manifest, fold_ids, y = load_fusion_inputs()
    features, base = prepare_slice_features(images,ids,image_hash,required)
    expert_indices = np.array([image_map[uid] for uid in manifest.StudyInstanceUID])
    protocol = {'modes':FUSION_MODES,'seeds':FUSION_SEEDS,'epochs':FUSION_EPOCHS,'batch_size':4,
        'optimizer':'AdamW lr=.001 weight_decay=.0001','inputs':'Version10 frozen ResNet18 slice embeddings; 3 planes x 8 slices x 512.',
        'fusion':'Mean, elementwise max, or shared gated MIL attention within each plane; concatenate planes.',
        'attention':'w[tanh(Vh) * sigmoid(Uh)], softmax across slices; hidden=64; zero-initialized w.',
        'head':'Same 1536->64->12 head and initial parameters for every mode.',
        'sampling':'Exact Version10 per-fold expert/weak balanced sample indices.',
        'loss':'Version10 masked per-study BCE; source weights 1/.25; training-expert-only pos_weight.',
        'selection':'Fixed final epoch; no held-out tuning; seed42 attention-minus-mean primary.',
        'evaluation':'Same 58 expert studies, study-disjoint 3-fold OOF; patient mapping unverified.',
        'paper_status':'Max is MRNet-inspired aggregation only. Gated attention adapts Ilse2018; not CoPAS/KAMRNet reproduction.',
        'image_identity_sha256':image_hash}
    protocol_hash = hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    protocol['sha256'] = protocol_hash
    (FUSION_DIR/'protocol.json').write_text(json.dumps(protocol,indent=2))
    predictions, summaries, classwise, history, weight_outputs = {}, [], [], [], {}
    for seed in FUSION_SEEDS:
        for mode in FUSION_MODES:
            oof = np.full(y.shape,np.nan,dtype=np.float32)
            weights_oof = np.full((len(y),3,8),np.nan,dtype=np.float32)
            seen = np.zeros(len(y),dtype=np.int8)
            for fold,frame in enumerate(frames):
                validation = np.flatnonzero(fold_ids == fold)
                train_index = np.array([image_map[uid] for uid in frame.StudyInstanceUID])
                targets = frame[TARGETS].to_numpy(dtype=np.float32)
                source_weight = frame.loss_weight.to_numpy(dtype=np.float32)
                draws = np.load(Path('/kaggle/working/m3_expanded_comparison')/f'sampling_seed{seed}_fold{fold}.npy')
                assert np.array_equal(draws,expanded_sampling_schedule(frame,seed+100*fold))
                assert np.all(frame.label_source.eq('expert').to_numpy()[draws].reshape(-1,4).sum(1)==2)
                expert_targets = frame.loc[frame.label_source.eq('expert'),TARGETS].to_numpy(dtype=np.float32)
                positive = expert_targets.sum(0)
                pos_weight = torch.tensor(np.clip((len(expert_targets)-positive)/positive,1,5),device=DEVICE)
                # Recreate the exact Version10 initial classifier and RNG state.
                set_seed(seed+100*fold)
                initial = MatchedInputModel('resnet18_pretrained_frozen')
                head_state = copy.deepcopy(initial.head.state_dict())
                training_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state_all()
                del initial
                model = SliceFusionHead(mode).to(DEVICE)
                model.head.load_state_dict(head_state)
                torch.set_rng_state(training_rng)
                torch.cuda.set_rng_state_all(cuda_rng)
                checkpoint = FUSION_DIR/f'{mode}_seed{seed}_fold{fold}.pt'
                frame_hash = hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
                draw_hash = hashlib.sha256(draws.tobytes()).hexdigest()
                fit_history = []
                if checkpoint.exists():
                    saved = torch.load(checkpoint,map_location='cpu',weights_only=False)
                    assert saved['protocol_hash']==protocol_hash and saved['frame_hash']==frame_hash and saved['draw_hash']==draw_hash
                    model.load_state_dict(saved['state_dict'])
                    fit_history = saved['history']
                else:
                    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
                    for epoch in range(FUSION_EPOCHS):
                        model.train()
                        schedule = draws[epoch]
                        loader = DataLoader(TensorDataset(features[train_index[schedule]],
                            torch.from_numpy(targets[schedule]),torch.from_numpy(source_weight[schedule])),
                            batch_size=4,shuffle=False)
                        total,count = 0.,0
                        started = time.time()
                        for bx,by,bw in loader:
                            optimizer.zero_grad(set_to_none=True)
                            logits = model(bx.to(DEVICE))
                            loss = masked_study_loss(logits,by.to(DEVICE),bw.to(DEVICE),pos_weight)
                            assert torch.isfinite(loss)
                            loss.backward()
                            optimizer.step()
                            total+=loss.item()*len(bx)
                            count+=len(bx)
                        row={'mode':mode,'seed':seed,'fold':fold,'epoch':epoch+1,'loss':total/count,'seconds':time.time()-started}
                        fit_history.append(row)
                        print(json.dumps(row),flush=True)
                    torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                        'protocol_hash':protocol_hash,'frame_hash':frame_hash,'draw_hash':draw_hash,
                        'mode':mode,'seed':seed,'fold':fold,'history':fit_history,
                        'shared_encoder':'shared_frozen_encoder.pt'},checkpoint)
                history.extend(fit_history)
                model.eval()
                with torch.no_grad():
                    logits,weights = model(features[expert_indices[validation]].to(DEVICE),return_attention=True)
                    prob = logits.sigmoid().cpu().numpy()
                    if weights is not None:
                        weights_oof[validation]=weights.cpu().numpy()
                oof[validation],seen[validation]=prob,seen[validation]+1
                restored=SliceFusionHead(mode).to(DEVICE)
                restored.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['state_dict'])
                restored.eval()
                with torch.no_grad():
                    actual_image=torch.from_numpy(np.array(images[expert_indices[validation[:1]]],copy=True)).to(DEVICE)
                    replay=restored(encode_slice_embeddings(base,actual_image)).sigmoid().cpu().numpy()[0]
                assert np.allclose(replay,prob[0],atol=5e-5,rtol=1e-4)
                print(f'PASS image-path checkpoint reload: {mode} seed={seed} fold={fold}',flush=True)
                del model,restored
            assert (seen==1).all() and np.isfinite(oof).all()
            predictions[(mode,seed)]=oof
            detail=metrics(y,oof)
            detail.insert(0,'seed',seed)
            detail.insert(0,'mode',mode)
            classwise.append(detail)
            summaries.append({'mode':mode,'seed':seed,'macro_auc':detail.roc_auc.mean(),'macro_ap':detail.average_precision.mean()})
            private=pd.DataFrame(oof,columns=TARGETS)
            private.insert(0,'fold',fold_ids)
            private.insert(0,'StudyInstanceUID',manifest.StudyInstanceUID)
            private.to_csv(FUSION_DIR/f'{mode}_seed{seed}_oof_PRIVATE.csv',index=False)
            if mode=='gated_attention':
                assert np.isfinite(weights_oof).all() and np.allclose(weights_oof.sum(2),1,atol=1e-6)
                np.savez_compressed(FUSION_DIR/f'attention_seed{seed}_PRIVATE.npz',
                    weights=weights_oof,study_ids=manifest.StudyInstanceUID.to_numpy(dtype=str),fold=fold_ids)
                weight_outputs[seed]=weights_oof
            pd.DataFrame(summaries).to_csv(FUSION_DIR/'summary_by_seed.csv',index=False)
            pd.DataFrame(history).to_csv(FUSION_DIR/'training_history.csv',index=False)
    pd.concat(classwise,ignore_index=True).to_csv(FUSION_DIR/'classwise_by_seed.csv',index=False)
    rng=np.random.default_rng(20261121)
    draws=[]
    primary=predictions[('gated_attention',42)]
    for _ in range(10000):
        index=rng.integers(0,len(y),len(y))
        if np.any(y[index].sum(0)==0) or np.any(y[index].sum(0)==len(index)):
            continue
        auc=lambda prediction: np.mean([roc_auc_score(y[index,j],prediction[index,j]) for j in range(12)])
        draws.append([auc(primary)-auc(predictions[(control,42)]) for control in ['mean','max']])
        if len(draws)==1000:
            break
    assert len(draws)==1000
    contrasts=[]
    for j,control in enumerate(['mean','max']):
        lower,upper=np.percentile(np.asarray(draws)[:,j],[2.5,97.5])
        contrasts.append({'contrast':f'attention_minus_{control}','primary_seed':42,
            'macro_auc_delta':float(metrics(y,primary).roc_auc.mean()-metrics(y,predictions[(control,42)]).roc_auc.mean()),
            'conditional_ci95_lower':float(lower),'conditional_ci95_upper':float(upper),
            'status':'Primary prespecified contrast' if control=='mean' else 'Exploratory contrast; not multiplicity adjusted',
            'caveat':'Conditional on fitted OOF models; retraining dependence and patient clustering not captured.'})
    pd.DataFrame(contrasts).to_csv(FUSION_DIR/'paired_primary_seed_intervals.csv',index=False)
    summary=pd.DataFrame(summaries).groupby('mode').agg(auc_mean=('macro_auc','mean'),auc_seed_sd=('macro_auc','std'),
        ap_mean=('macro_ap','mean'),ap_seed_sd=('macro_ap','std'))
    summary.to_csv(FUSION_DIR/'seed_summary.csv')
    print(summary.to_string())
    print(pd.DataFrame(contrasts).to_string(index=False))
    (FUSION_DIR/'completion.json').write_text(json.dumps({'status':'complete','models':3,'seeds':3,'folds':3,
        'checkpoints_reloaded_via_images':27,'expert_evaluation_studies':58,
        'architecture_implemented':'Gated slice attention; evidence of better performance depends on observed results.',
        'limits':['Not a reproduction of complete paper systems.','Attention weights are not validated lesion localization.',
                  'Frozen ImageNet encoder, only eight sampled slices per plane.','Only 58 expert evaluation studies.']},indent=2))
    return summary,pd.DataFrame(contrasts)
