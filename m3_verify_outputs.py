"""Verify a post-training stage without retraining; usable in Kaggle or locally."""
from pathlib import Path
import csv
import hashlib
import json


def verify_stage(stage, base='/kaggle/working'):
    root=Path(base)/stage
    completion=json.loads((root/'completion.json').read_text())
    assert completion['status'] in ('complete','inference_verified_ui_pending'), completion
    checks={}
    def rows(name):
        with (root/name).open(newline='',encoding='utf-8') as stream:
            return list(csv.DictReader(stream))
    if stage=='m3_gradcam':
        import numpy as np
        from PIL import Image
        assert len(rows('gradcam_cases.csv'))==36
        for case in range(1,4):
            for target in range(12):
                stem=f'case{case}_target{target:02d}'
                with Image.open(root/(stem+'.png')) as image:
                    image.verify()
                with np.load(root/(stem+'_PRIVATE.npz'),allow_pickle=False) as data:
                    cam=data['cam']
                    assert cam.shape==(3,8,224,224) and np.isfinite(cam).all()
                    assert cam.min()>=0 and cam.max()<=1.000001
        checks={'decoded_grids':36,'finite_bounded_maps':36}
    elif stage=='m3_missing_planes':
        assert len(rows('missing_plane_by_seed.csv'))==21
        assert len(rows('missing_plane_classwise.csv'))==252
        predictions=list(root.glob('*_seed*_oof_PRIVATE.csv'))
        assert len(predictions)==21
        for path in predictions:
            assert len(rows(path.name))==58
        assert completion['baseline_checkpoints_replayed']==9
        checks={'oof_files':21,'studies_per_oof':58,'classwise_rows':252}
    elif stage=='m3_efficiency':
        timings=rows('raw_timings.csv'); memory=rows('memory_runs.csv'); summary=rows('summary.csv')
        assert len(timings)==360 and len(memory)==12 and len(summary)==4
        assert all(float(r['batch_ms'])>0 for r in timings)
        assert len(completion['checkpoint_replays'])==2 and all(r['passed'] for r in completion['checkpoint_replays'])
        assert all(float(r['peak_allocated_MiB'])>0 for r in summary)
        checks={'timing_rows':360,'memory_runs':12,'checkpoint_replays':2}
    elif stage=='m3_integrated_demo':
        assert len(rows('demo_predictions.csv'))==252 and len(rows('prediction_replays.csv'))==21
        assert completion['prediction_replays']==21 and completion['cam_score_checks']==36
        assert completion['all_absent_rejections']==3
        document=(root/'index.html').read_text(encoding='utf-8')
        assert '__PAYLOAD__' not in document and 'application/json' in document
        checks={'prediction_rows':252,'replays':21,'attribution_score_checks':36,
                'browser_verified':completion.get('browser_verification',{}).get('actual_case_plane_states')==24}
    else:
        raise ValueError('Unknown post-training stage: '+stage)
    receipt={'status':'passed','stage':stage,'checks':checks,
             'scope':'File integrity and output checks; historical inference assertions are in completion.json. Does not rerun training or replace browser testing.',
             'completion_status':completion['status'],
             'file_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.iterdir()) if p.is_file() and p.name!='final_audit.json'}}
    (root/'final_audit.json').write_text(json.dumps(receipt,indent=2))
    print('PASS:',stage,checks)
    return receipt


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['m3_gradcam','m3_missing_planes','m3_efficiency','m3_integrated_demo'])
    parser.add_argument('--base',default='/kaggle/working')
    args=parser.parse_args()
    verify_stage(args.stage,args.base)
