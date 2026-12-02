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

TARGETS = ['ACL','MCL','Medial Meniscus','Lateral Meniscus','Medial OA',
           'Lateral OA','PF OA','Effusion','Synovitis',"Baker's",'Contusion','Fracture']
PLANES = ['Sagittal','Coronal','Axial']
OUT = Path('/kaggle/working/m3_explanations_robustness')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def locate_artifacts():
    roots = [Path('/kaggle/working')]
    roots += [p.parent for depth in range(1,5) for p in Path('/kaggle/input').glob('*/'*depth+'rsna_expert_multislice_224.npz')]
    for root in roots:
        if (root/'m3_slice_fusion/shared_frozen_encoder.pt').is_file() and (root/'rsna_expert_multislice_224.npz').is_file():
            return root
    raise FileNotFoundError('Attach saved Module 1 Version 11 output as notebook input. '
                            'Need expert NPZ, manifest, split and m3_slice_fusion checkpoints. Do not rerun training.')


class AuditModel(nn.Module):
    def __init__(self, encoder_state, head_state):
        super().__init__()
        self.encoder = nn.Sequential(*list(resnet18(weights=None).children())[:-1], nn.Flatten())
        self.encoder.load_state_dict(encoder_state['encoder'])
        self.register_buffer('mean', encoder_state['mean'])
        self.register_buffer('std', encoder_state['std'])
        self.head = nn.Sequential(nn.Linear(1536,64),nn.SiLU(),nn.Dropout(.25),nn.Linear(64,12))
        self.head.load_state_dict({k.removeprefix('head.'):v for k,v in head_state.items()})
        self.requires_grad_(False)
        self.eval()

    def features(self, x):
        rgb = x.reshape(-1,1,224,224).float().div(255).repeat(1,3,1,1)
        chunks = [self.encoder((p-self.mean)/self.std) for p in rgb.split(8)]
        return torch.cat(chunks).reshape(len(x),3,8,512).mean(2)

    def predict_features(self, features, present):
        present = torch.as_tensor(present,dtype=torch.bool,device=features.device)
        if present.shape != (3,) or not present.any():
            raise ValueError('At least one MRI plane must be available')
        # Explicit feature-space zero imputation; retained planes are unchanged.
        return self.head((features*present[None,:,None]).flatten(1))

    def gradcam(self, x, target):
        if x.shape != (1,3,8,224,224) or not 0 <= target < 12:
            raise ValueError('One complete study and a valid target required')
        activations = []
        hook = self.encoder[7].register_forward_hook(lambda m,i,o: activations.append(o))
        try:
            with torch.enable_grad():
                # Frozen parameters still permit input/activation gradients.
                rgb = x.reshape(24,1,224,224).float().div(255).repeat(1,3,1,1).requires_grad_()
                z = self.encoder((rgb-self.mean)/self.std)
                logits = self.head(z.reshape(1,3,8,512).mean(2).flatten(1))
                a = activations[0]
                g, = torch.autograd.grad(logits[0,target],a)
                assert torch.isfinite(g).all() and torch.isfinite(a).all()
                raw = (g.mean((2,3),keepdim=True)*a).sum(1).relu()
                raw = F.interpolate(raw[:,None],size=(224,224),mode='bilinear',align_corners=False)[:,0]
                peak = raw.amax()
                # One scale across all slices/planes, preserving relative magnitude.
                cam = raw/peak if peak > 0 else torch.zeros_like(raw)
                assert torch.isfinite(cam).all()
                return logits.detach(),cam.reshape(3,8,224,224).detach().cpu().numpy(),float(peak.detach())
        finally:
            hook.remove()



def run_gradcam():
    root=locate_artifacts()
    dest=Path('/kaggle/working/m3_gradcam'); dest.mkdir(exist_ok=True)
    source=root/'m3_slice_fusion'
    manifest=pd.read_csv(root/'rsna_labeled_manifest.csv',dtype={'StudyInstanceUID':str})
    split=pd.read_csv(root/'rsna_expert_3fold_split.csv',dtype={'StudyInstanceUID':str})
    folds=manifest[['StudyInstanceUID']].merge(split,on='StudyInstanceUID',validate='one_to_one').fold.to_numpy()
    with np.load(root/'rsna_expert_multislice_224.npz',allow_pickle=False) as data:
        images,y=data['images'],data['labels']
    assert images.shape==(58,3,8,224,224) and images.dtype==np.uint8
    assert np.array_equal(y,manifest[TARGETS].to_numpy())
    original=pd.read_csv(source/'mean_seed42_oof_PRIVATE.csv',dtype={'StudyInstanceUID':str})
    assert original.StudyInstanceUID.tolist()==manifest.StudyInstanceUID.tolist()
    assert np.array_equal(original.fold.to_numpy(),folds)
    encoder=torch.load(source/'shared_frozen_encoder.pt',map_location='cpu',weights_only=False)
    records=[]; provenance=[]
    for fold in range(3):
        row=int(np.flatnonzero(folds==fold)[0])
        path=source/f'mean_seed42_fold{fold}.pt'
        saved=torch.load(path,map_location='cpu',weights_only=False)
        assert saved['fold']==fold and saved['seed']==42 and saved['mode']=='mean'
        model=AuditModel(encoder,saved['state_dict']).to(DEVICE).eval()
        x=torch.from_numpy(images[row:row+1]).to(DEVICE)
        with torch.no_grad():
            expected=model.predict_features(model.features(x),[True]*3).sigmoid().cpu().numpy()[0]
        assert np.allclose(expected,original[TARGETS].iloc[row].to_numpy(dtype=float),atol=5e-5,rtol=1e-4)
        n_hooks=len(model.encoder[7]._forward_hooks)
        for target in range(12):
            logits,cam,peak=model.gradcam(x,target)
            assert np.allclose(logits.sigmoid().cpu().numpy()[0],expected,atol=5e-5,rtol=1e-4)
            assert cam.shape==(3,8,224,224) and np.isfinite(cam).all() and cam.min()>=0 and cam.max()<=1.000001
            assert len(model.encoder[7]._forward_hooks)==n_hooks
            assert all(p.grad is None for p in model.parameters())
            if peak==0: assert not cam.any()
            else: assert np.isclose(cam.max(),1)
            if target==0:
                _,again,_=model.gradcam(x,target)
                assert np.allclose(cam,again,atol=1e-6)
            fig,axes=plt.subplots(3,8,figsize=(16,6))
            for plane in range(3):
                for s in range(8):
                    ax=axes[plane,s]
                    ax.imshow(images[row,plane,s],cmap='gray',vmin=0,vmax=255)
                    ax.imshow(cam[plane,s],cmap='jet',vmin=0,vmax=1,alpha=.45*(cam[plane,s]>0))
                    ax.axis('off')
                    ax.set_title(f'{PLANES[plane]} {s+1}',fontsize=8)
            fig.suptitle(f'Held-out case {fold+1} | {TARGETS[target]} | label={int(y[row,target])} | p={expected[target]:.3f}\n'
                'Grad-CAM: coarse model attribution; not validated lesion localization. '+
                ('Zero positive attribution.' if peak==0 else 'Shared scale across all 24 slices.'),fontsize=10)
            fig.tight_layout(); fig.savefig(dest/f'case{fold+1}_target{target:02d}.png',dpi=130); plt.close(fig)
            np.savez_compressed(dest/f'case{fold+1}_target{target:02d}_PRIVATE.npz',cam=cam)
            records.append({'case':fold+1,'fold':fold,'target':TARGETS[target],'label':int(y[row,target]),
                'probability':float(expected[target]),'raw_positive_peak':peak})
        provenance.append({'fold':fold,'checkpoint':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        print(f'PASS: held-out fold {fold}; checkpoint replay, 12 target maps, deterministic repeat and hook cleanup.',flush=True)
        del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    pd.DataFrame(records).to_csv(dest/'gradcam_cases.csv',index=False)
    audit={'status':'complete','model':'Version11 mean pooling frozen ResNet18','seed':42,
        'case_selection':'First held-out row per fold, selected without inspecting predictions; all targets',
        'cases':3,'target_specific_maps':36,'slices_per_map':24,'checkpoint_replays':3,
        'layer':'ResNet18 layer4 output','target_score':'Pre-sigmoid target logit',
        'normalization':'Single positive maximum per study-target across all planes/slices; zero-safe',
        'method':'Selvaraju et al., ICCV 2017',
        'source':'https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html',
        'limitations':['Coarse attribution, not segmentation or validated lesion localization.',
                      'Only 58 expert studies. Study-disjoint folds; patient grouping unverified.',
                      'Not clinical validation. Zero positive maps do not establish absence of disease.'],
        'checkpoints':provenance}
    (dest/'completion.json').write_text(json.dumps(audit,indent=2))
    from IPython.display import display,Image,Markdown
    display(Markdown('### Grad-CAM completed: 3 held-out cases × 12 targets\n'
        'Maps explain model scores; they do not establish lesion location or clinical validity. '
        'All 36 grids are saved under `/kaggle/working/m3_gradcam`.'))
    for case in (1,2,3): display(Image(filename=str(dest/f'case{case}_target00.png')))
    print(json.dumps(audit,indent=2),flush=True)
    return audit

gradcam_audit=run_gradcam()
