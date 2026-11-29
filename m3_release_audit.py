"""Consolidate saved M3 evidence. Does not retrain models or repeat GPU timing."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import platform
import shutil
from datetime import datetime, timezone
import pandas as pd
import numpy as np

TARGETS=['ACL','MCL','Medial Meniscus','Lateral Meniscus','Medial OA','Lateral OA','PF OA','Effusion','Synovitis',"Baker's",'Contusion','Fracture']
STAGES=['m3_gradcam','m3_missing_planes','m3_efficiency','m3_integrated_demo']


def locate_file(name):
    p=Path('/kaggle/working')/name
    if p.is_file():
        return p
    for depth in range(1,5):
        matches=sorted(Path('/kaggle/input').glob('*/'*depth+name))
        if matches:
            return matches[0]
    raise FileNotFoundError('Attach private Version 11 artifact snapshot and Version 15 notebook outputs: '+name)


def run_release_audit():
    out=Path('/kaggle/working/m3_release');out.mkdir(parents=True,exist_ok=True)
    root=locate_file('m3_slice_fusion/shared_frozen_encoder.pt').parent.parent
    manifest=pd.read_csv(root/'rsna_labeled_manifest.csv',dtype={'StudyInstanceUID':str})
    split=pd.read_csv(root/'rsna_expert_3fold_split.csv',dtype={'StudyInstanceUID':str})
    assert len(manifest)==58 and not manifest.StudyInstanceUID.duplicated().any()
    aligned=manifest[['StudyInstanceUID']].merge(split,on='StudyInstanceUID',validate='one_to_one')
    assert sorted(aligned.fold.value_counts().tolist())==[19,19,20]
    assert manifest[TARGETS].isin([0,1]).all().all()
    evidence={};hash_checks=0
    for stage in STAGES:
        receipt_path=locate_file(stage+'/final_audit.json')
        saved=receipt_path.parent;dest=out.parent/stage
        if saved!=dest:
            shutil.copytree(saved,dest,dirs_exist_ok=True)
        completion=json.loads((dest/'completion.json').read_text())
        receipt=json.loads((dest/'final_audit.json').read_text())
        assert completion['status']=='complete',(stage,completion['status'])
        assert receipt['status'] in ('passed','complete'),(stage,receipt['status'])
        for name,digest in receipt.get('file_sha256',{}).items():
            assert Path(name).name==name
            assert hashlib.sha256((dest/name).read_bytes()).hexdigest()==digest,(stage,name)
            hash_checks+=1
        evidence[stage]={'completion':completion,'receipt_sha256':hashlib.sha256((dest/'final_audit.json').read_bytes()).hexdigest()}
    assert evidence['m3_gradcam']['completion']['target_specific_maps']==36
    assert evidence['m3_missing_planes']['completion']['baseline_checkpoints_replayed']==9
    eff=evidence['m3_efficiency']['completion']
    assert eff['timing_rows']==360 and eff['memory_runs']==12
    assert all(r['passed'] for r in eff['checkpoint_replays'])
    demo=evidence['m3_integrated_demo']['completion']
    assert demo['prediction_replays']==21 and demo['cam_score_checks']==36 and demo['all_absent_rejections']==3
    assert demo['browser_verification']['actual_case_plane_states']==24
    assert demo['browser_verification']['actual_target_images_decoded']==36
    training_checks=[];summary_records=[]
    for folder,identity,arms,n_checkpoints in [
        ('m3_expanded_comparison','model',['cnn_scratch','resnet18_pretrained_frozen'],18),
        ('m3_slice_fusion','mode',['mean','max','gated_attention'],27)]:
        p=root/folder
        complete=json.loads((p/'completion.json').read_text())
        assert complete['status']=='complete'
        assert len(list(p.glob('*_seed*_fold*.pt')))==n_checkpoints
        scores=pd.read_csv(p/'summary_by_seed.csv')
        assert len(scores)==3*len(arms)
        assert np.isfinite(scores[['macro_auc','macro_ap']]).all().all()
        for arm in arms:
            for seed in (42,43,44):
                frame=pd.read_csv(p/f'{arm}_seed{seed}_oof_PRIVATE.csv',dtype={'StudyInstanceUID':str})
                assert frame.StudyInstanceUID.tolist()==manifest.StudyInstanceUID.tolist()
                assert np.array_equal(frame.fold.to_numpy(),aligned.fold.to_numpy())
                probs=frame[TARGETS].to_numpy()
                assert np.isfinite(probs).all() and ((probs>=0)&(probs<=1)).all()
        for fold in (0,1,2):
            train=pd.read_csv(root/'m3_expanded_comparison'/f'fold_{fold}_training_manifest_PRIVATE.csv',dtype={'StudyInstanceUID':str})
            held=set(aligned.loc[aligned.fold==fold,'StudyInstanceUID'])
            assert held.isdisjoint(train.StudyInstanceUID)
        for arm,g in scores.groupby(identity):
            summary_records.append({'experiment':folder,'arm':arm,'macro_auc_seed_mean':float(g.macro_auc.mean()),'macro_ap_seed_mean':float(g.macro_ap.mean())})
        training_checks.append({'experiment':folder,'saved_checkpoints':n_checkpoints,'oof_studies_per_arm_seed':58,'held_out_study_exclusion':True,'scope':'Saved files/receipts verified; no new model execution in this audit'})
        dest=out/'aggregate_results'/folder;dest.mkdir(parents=True,exist_ok=True)
        for name in ('summary_by_seed.csv','classwise_by_seed.csv','classwise_seed_summary.csv','paired_primary_seed_intervals.csv','research_paper_comparison.csv','paper_target_compatibility.csv','research_sources.json'):
            if (p/name).is_file():
                shutil.copy2(p/name,dest/name)
    for stage,names in {
        'm3_missing_planes':['missing_plane_summary.csv','missing_plane_classwise.csv','missing_plane_conditional_intervals.csv'],
        'm3_efficiency':['summary.csv','model_sizes.csv','memory_runs.csv','raw_timings.csv'],
        'm3_integrated_demo':['prediction_replays.csv']}.items():
        dest=out/'aggregate_results'/stage;dest.mkdir(parents=True,exist_ok=True)
        for name in names:
            shutil.copy2(out.parent/stage/name,dest/name)
    pd.DataFrame(summary_records).to_csv(out/'experiment_summary.csv',index=False)
    environment={'python':platform.python_version(),'platform':platform.platform(),
                 'installed_distributions':dict(sorted((d.metadata.get('Name','unknown'),d.version) for d in importlib.metadata.distributions()))}
    (out/'runtime_environment.json').write_text(json.dumps(environment,indent=2))
    result={'status':'saved_evidence_verified','timestamp_utc':datetime.now(timezone.utc).isoformat(),
            'expert_studies':58,'expert_fold_sizes':aligned.fold.value_counts().sort_index().to_dict(),
            'patient_grouping_verified':False,'training_evidence':training_checks,'post_training_evidence':evidence,
            'previous_receipt_file_hashes_checked':hash_checks,
            'remaining':['University report/template and rubric review','Supervisor agreement on unsupported secondary-target scope; dataset acquisition paused','Full clean-room training rerun and arbitrary DICOM upload are not demonstrated'],
            'audit_scope':'Saved artifact consistency and integrity; does not claim new training, inference, timing or clinical validation.'}
    (out/'completion.json').write_text(json.dumps(result,indent=2))
    inventory={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob('*')) if p.is_file() and p.name!='file_manifest.json'}
    (out/'file_manifest.json').write_text(json.dumps(inventory,indent=2))
    print(pd.DataFrame(summary_records).to_string(index=False))
    print('PASS: M3 saved evidence verified; 58 expert studies; 18 expanded and 27 fusion checkpoints; four post-training stages preserved.')
    print('This does not close the dataset limitation or replace the university report/rubric review.')
    return result


if __name__=='__main__':
    release_audit=run_release_audit()
