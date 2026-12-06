from pathlib import Path
import base64, gc, hashlib, html, io, itertools, json, shutil
import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision.models import resnet18
from PIL import Image
from IPython.display import HTML, display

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

TEMPLATE='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Module 1 — MRI research demonstration</title>\n<style>\n:root{color-scheme:dark;font:16px system-ui,sans-serif;background:#0b1420;color:#e7eef6}*{box-sizing:border-box}body{margin:0;padding:24px;max-width:1500px;margin:auto}h1{font-size:27px;margin:6px 0}h2{font-size:19px;margin:0 0 14px}p{color:#b6c6d8;line-height:1.5}header{margin-bottom:22px}.badge{color:#74dbcb;font-size:12px;text-transform:uppercase;letter-spacing:2px}.panel{background:#142131;border:1px solid #2c4058;border-radius:14px;padding:20px;margin-bottom:18px}.controls{display:flex;gap:18px;flex-wrap:wrap;align-items:end}label{display:block;font-size:14px;color:#b6c6d8}select,button{font:inherit;background:#20334a;color:#fff;border:1px solid #4c6580;padding:10px;border-radius:7px;margin-top:6px}button{cursor:pointer}input{accent-color:#68d5c4}.checks{display:flex;gap:15px;margin:12px 0}.layout{display:grid;grid-template-columns:minmax(310px,1fr) minmax(360px,1.4fr);gap:18px}table{width:100%;border-collapse:collapse;font-size:14px}td,th{text-align:left;padding:10px 6px;border-bottom:1px solid #2c4058}th{color:#a5bbd3}tr.selected{background:#263d51}td:nth-child(n+2),th:nth-child(n+2){text-align:right}.note{font-size:13px;color:#a9bfd5}.warning{padding:12px;background:#3a2d1d;border-left:3px solid #e9b968;border-radius:4px}#map{width:100%;height:auto;border-radius:7px}#status{min-height:22px;color:#74dbcb}#viewer.hidden{display:none}a{color:#7fded2}details{margin-top:15px}summary{cursor:pointer;color:#b9d9ed}footer{font-size:13px;color:#a9bfd5}@media(max-width:850px){body{padding:12px}.layout{grid-template-columns:1fr}h1{font-size:23px}}\n</style></head><body>\n<header><span class="badge">FYP · Module 1 · M3</span><h1>Knee MRI research demonstration</h1><p>Explore three held-out studies, multi-plane predictions and target-specific Grad-CAM.</p></header>\n<section class="panel"><div class="controls"><label>Held-out study<select id="case" aria-label="Held-out study"></select></label><label>Grad-CAM target<select id="target" aria-label="Grad-CAM target"></select></label><button id="reset">Restore all planes</button><button id="export">Download case scores</button></div>\n<p id="provenance" class="note"></p><label>Available MRI planes</label><div class="checks"><label><input id="p0" type="checkbox" checked>Sagittal</label><label><input id="p1" type="checkbox" checked>Coronal</label><label><input id="p2" type="checkbox" checked>Axial</label></div><div id="status" role="status" aria-live="polite"></div>\n<p class="note">Removing a plane zeroes its pooled feature vector without rescaling or retraining. The controls explore predictions computed from the saved model during demo generation.</p></section>\n<div class="layout"><section class="panel"><h2>Model scores and expert labels</h2><p class="note">Scores are uncalibrated sigmoid outputs, not diagnostic certainty. Δ is the change from all three planes.</p><div id="scores"></div></section>\n<section class="panel"><h2>Target-specific image attribution</h2><div id="camnote" class="warning"></div><div id="viewer"><img id="map" alt="Grad-CAM across sagittal, coronal and axial MRI slices"></div><p class="note">Each grid shows all 24 sampled slices. One positive scale is shared across the study and target. This is coarse attribution, not a validated lesion boundary. Heatmaps are shown only with all planes present.</p></section></div>\n<section class="panel"><h2>What this demonstration covers</h2><p>Frozen pretrained ResNet18, mean pooling of eight slices per plane, concatenation of three plane features, and a 12-target classifier. Seed 42; each case uses the checkpoint whose validation fold contains that case. Cases are the first held-out row per fold, selected without looking at predictions.</p>\n<p class="warning">Research prototype. Only 58 studies have expert labels. Weak labels are not expert ground truth. Attention fusion did not outperform mean pooling. Study-level splits are verified; patient-level independence is unverified. PCL, LCL, IFP and plica are unsupported by this model\'s labels. Baker\'s cyst is the supported cyst target.</p>\n<details><summary>Reproducibility and scope</summary><p>This self-contained file is an offline replay of verified inference on three cached RSNA studies, not an arbitrary DICOM upload service. The pipeline loads MRI slices and the appropriate checkpoint, computes all seven valid plane combinations, and checks them against saved out-of-fold predictions. Every target\'s displayed attribution is checked against the same checkpoint\'s full-plane prediction. No browser request sends MRI data to another service. Keep the exported research artifacts private.</p><pre id="audit" style="white-space:pre-wrap;font-size:12px"></pre></details></section>\n<footer>Module 1 · 3 planes × 8 sampled slices × 224 × 224 · Experimental predictions; no clinical validation</footer>\n<script id="payload" type="application/json">__PAYLOAD__</script><script>\n\'use strict\';\nconst D=JSON.parse(document.getElementById(\'payload\').textContent),$=id=>document.getElementById(id);\nD.cases.forEach((c,i)=>$(\'case\').add(new Option(`Case ${i+1} · held-out fold ${c.fold}`,i)));\nD.targets.forEach((t,i)=>$(\'target\').add(new Option(t,i)));\nfunction planeKey(){return [0,1,2].map(i=>$(\'p\'+i).checked?\'1\':\'0\').join(\'\');}\nfunction render(){const c=D.cases[Number($(\'case\').value)],t=Number($(\'target\').value),key=planeKey();\n $(\'provenance\').textContent=`Case ${c.case} · held-out fold ${c.fold} · ${c.checkpoint} · 24 sampled slices`;\n $(\'export\').disabled=key===\'000\';$(\'viewer\').classList.toggle(\'hidden\',key!==\'111\');\n if(key===\'000\'){$(\'status\').textContent=\'Select at least one plane. No prediction is produced.\';$(\'scores\').replaceChildren();$(\'camnote\').textContent=\'No images available for inference.\';return;}\n const p=c.predictions[key],base=c.predictions[\'111\'];$(\'status\').textContent=key===\'111\'?\'All three planes available.\':\'Simulated missing-plane inference. Results may degrade.\';\n const table=document.createElement(\'table\');table.innerHTML=\'<thead><tr><th>Target</th><th>Score</th><th>Δ score</th><th>Expert label</th></tr></thead>\';\n const body=document.createElement(\'tbody\');D.targets.forEach((name,j)=>{const r=document.createElement(\'tr\');if(j===t)r.className=\'selected\';[name,p[j].toFixed(3),(p[j]-base[j]>=0?\'+\':\'\')+(p[j]-base[j]).toFixed(3),c.labels[j]===1?\'Present\':\'Absent\'].forEach(v=>{const td=document.createElement(\'td\');td.textContent=v;r.append(td);});body.append(r);});table.append(body);$(\'scores\').replaceChildren(table);\n $(\'camnote\').textContent=key===\'111\'?`${D.targets[t]} · full-plane Grad-CAM · expert label: ${c.labels[t]?\'present\':\'absent\'}`:\'Grad-CAM hidden: these maps explain the full-plane score. Restore all planes to view the matching attribution.\';\n if(key===\'111\'){$(\'map\').src=c.maps[t];$(\'map\').alt=`Case ${c.case}, ${D.targets[t]}, full-plane Grad-CAM across 24 MRI slices`;}\n}\n[\'case\',\'target\',\'p0\',\'p1\',\'p2\'].forEach(id=>$(id).addEventListener(\'change\',render));\n$(\'reset\').addEventListener(\'click\',()=>{[0,1,2].forEach(i=>$(\'p\'+i).checked=true);render();});\n$(\'export\').addEventListener(\'click\',()=>{const c=D.cases[Number($(\'case\').value)],key=planeKey();if(key===\'000\')return;const text=JSON.stringify({case:c.case,fold:c.fold,planes_present:key,targets:D.targets,scores:c.predictions[key],expert_labels:c.labels,checkpoint:c.checkpoint,scope:\'Research demo; uncalibrated scores\'},null,2);const url=URL.createObjectURL(new Blob([text],{type:\'application/json\'})),a=document.createElement(\'a\');a.href=url;a.download=`module1_case${c.case}_${key}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});\n$(\'audit\').textContent=JSON.stringify(D.audit,null,2);render();\n</script></body></html>\n'

TARGETS=['ACL','MCL','Medial Meniscus','Lateral Meniscus','Medial OA','Lateral OA','PF OA','Effusion','Synovitis',"Baker's",'Contusion','Fracture']
PLANES=['Sagittal','Coronal','Axial']
OUT=Path('/kaggle/working/m3_integrated_demo')

def find_file(name):
    direct=Path('/kaggle/working')/name
    if direct.is_file():
        return direct
    for depth in range(1,5):
        matches=sorted(Path('/kaggle/input').glob('*/'*depth+name))
        if matches:
            return matches[0]
    raise FileNotFoundError('Attach Version 11 private artifacts and Version 14 notebook outputs: '+name)

def build_demo():
    OUT.mkdir(parents=True,exist_ok=True)
    root=find_file('m3_slice_fusion/shared_frozen_encoder.pt').parent.parent
    for name in ('m3_gradcam','m3_missing_planes','m3_efficiency'):
        audit_path=find_file(name+'/final_audit.json')
        dest=OUT.parent/name
        if audit_path.parent!=dest:
            shutil.copytree(audit_path.parent,dest,dirs_exist_ok=True)
    camroot=OUT.parent/'m3_gradcam'
    missingroot=OUT.parent/'m3_missing_planes'
    manifest=pd.read_csv(root/'rsna_labeled_manifest.csv',dtype={'StudyInstanceUID':str})
    split=pd.read_csv(root/'rsna_expert_3fold_split.csv',dtype={'StudyInstanceUID':str})
    folds=manifest[['StudyInstanceUID']].merge(split,on='StudyInstanceUID',validate='one_to_one').fold.to_numpy()
    with np.load(root/'rsna_expert_multislice_224.npz',allow_pickle=False) as z:
        images,y=z['images'],z['labels']
    assert images.shape==(58,3,8,224,224) and images.dtype==np.uint8
    assert np.array_equal(y,manifest[TARGETS].to_numpy())
    camrecords=pd.read_csv(camroot/'gradcam_cases.csv')
    assert len(camrecords)==36
    encoder_path=root/'m3_slice_fusion/shared_frozen_encoder.pt'
    encoder=torch.load(encoder_path,map_location='cpu',weights_only=False)
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    cases=[]; checks=[]; rows=[]
    masks=[m for m in itertools.product((False,True),repeat=3) if any(m)]
    for fold in range(3):
        row=int(np.flatnonzero(folds==fold)[0])
        checkpoint=root/'m3_slice_fusion'/f'mean_seed42_fold{fold}.pt'
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert saved['seed']==42 and saved['fold']==fold and saved['mode']=='mean'
        model=AuditModel(encoder,saved['state_dict']).to(device).eval()
        x=torch.from_numpy(images[row:row+1].copy()).to(device)
        predictions={}
        with torch.inference_mode():
            features=model.features(x)
            for mask in masks:
                key=''.join('1' if v else '0' for v in mask)
                probs=model.predict_features(features,mask).sigmoid().cpu().numpy()[0]
                scenario='all_planes' if all(mask) else 'missing_'+'_'.join(PLANES[i] for i,v in enumerate(mask) if not v)
                reference=pd.read_csv(missingroot/f'{scenario}_seed42_oof_PRIVATE.csv')
                assert len(reference)==58 and np.array_equal(reference.fold.to_numpy(),folds)
                expected=reference.iloc[row][TARGETS].to_numpy(dtype=float)
                assert np.allclose(probs,expected,atol=5e-5,rtol=1e-4), (fold,key)
                assert np.isfinite(probs).all() and ((probs>=0)&(probs<=1)).all()
                predictions[key]=probs.tolist()
                checks.append({'case':fold+1,'fold':fold,'planes':key,'max_absolute_error':float(np.max(np.abs(probs-expected)))})
                for j,target in enumerate(TARGETS):
                    rows.append({'case':fold+1,'fold':fold,'planes':key,'target':target,'score':float(probs[j]),'expert_label':int(y[row,j])})
            try:
                model.predict_features(features,(False,False,False))
            except ValueError:
                pass
            else:
                raise AssertionError('All-absent input must be rejected')
        maps=[]
        for j,target in enumerate(TARGETS):
            rec=camrecords[(camrecords['case']==fold+1)&(camrecords.target==target)]
            assert len(rec)==1 and int(rec.iloc[0].fold)==fold and int(rec.iloc[0].label)==int(y[row,j])
            assert np.isclose(float(rec.iloc[0].probability),predictions['111'][j],atol=5e-5,rtol=1e-4)
            with Image.open(camroot/f'case{fold+1}_target{j:02d}.png') as im:
                im=im.convert('RGB');im.thumbnail((1600,1000))
                stream=io.BytesIO();im.save(stream,format='JPEG',quality=85)
                maps.append('data:image/jpeg;base64,'+base64.b64encode(stream.getvalue()).decode())
        cases.append({'case':fold+1,'fold':fold,'checkpoint':checkpoint.name,'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'labels':y[row].astype(int).tolist(),'predictions':predictions,'maps':maps})
        del model,x,features,saved
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print('Verified demo case',fold+1,'all seven scenarios and twelve attribution scores',flush=True)
    assert len(checks)==21 and len(rows)==252 and sum(len(c['maps']) for c in cases)==36
    audit={'status':'inference_verified_ui_pending','cases':3,'targets':12,'valid_plane_scenarios':7,'prediction_replays':21,'cam_score_checks':36,'all_absent_rejections':3,'device':str(device),'model':'Version 11 frozen ResNet18 mean pooling; seed42, held-out fold-specific heads','encoder_sha256':hashlib.sha256(encoder_path.read_bytes()).hexdigest(),'max_replay_absolute_error':max(v['max_absolute_error'] for v in checks),'ui_inference':'Offline replay of freshly verified PyTorch predictions','selection':'First held-out row per fold, independent of scores','case_checkpoints':[{k:v for k,v in c.items() if k in ('case','fold','checkpoint','checkpoint_sha256')} for c in cases]}
    payload={'targets':TARGETS,'cases':cases,'audit':audit}
    safe_json=json.dumps(payload,allow_nan=False).replace('<','\\u003c')
    document=TEMPLATE.replace('__PAYLOAD__',safe_json)
    assert '__PAYLOAD__' not in document
    (OUT/'index.html').write_text(document,encoding='utf-8')
    pd.DataFrame(rows).to_csv(OUT/'demo_predictions.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'prediction_replays.csv',index=False)
    (OUT/'completion.json').write_text(json.dumps(audit,indent=2))
    # Inline sandbox permits controls and case-score downloads, without network code.
    display(HTML('<iframe title="Module 1 integrated demo" sandbox="allow-scripts allow-downloads" style="width:100%;height:1250px;border:0" srcdoc="'+html.escape(document,quote=True)+'"></iframe>'))
    print(json.dumps(audit,indent=2))
    print('PASS: demo inference and artifacts verified; test browser controls before marking complete.')
    return audit

if __name__=='__main__':
    demo_audit=build_demo()
