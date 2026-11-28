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
