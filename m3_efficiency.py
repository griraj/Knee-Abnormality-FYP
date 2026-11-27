"""Post-training, matched-input CUDA efficiency benchmark; no retraining."""
from pathlib import Path
import gc, hashlib, io, json, platform, time, shutil
import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision.models import resnet18
import matplotlib.pyplot as plt

TARGETS = ['ACL','MCL','Medial Meniscus','Lateral Meniscus','Medial OA','Lateral OA','PF OA','Effusion','Synovitis',"Baker's",'Contusion','Fracture']
OUT = Path('/kaggle/working/m3_efficiency')

class EfficiencyModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        frozen = kind != 'cnn_scratch'
        if not frozen:
            self.encoder = nn.Sequential(nn.Conv2d(3,8,3,2,1,bias=False),nn.GroupNorm(4,8),nn.SiLU(),nn.Conv2d(8,16,3,2,1,bias=False),nn.GroupNorm(4,16),nn.SiLU(),nn.Conv2d(16,32,3,2,1,bias=False),nn.GroupNorm(8,32),nn.SiLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
            self.feature_dim = 32
        else:
            self.encoder = nn.Sequential(*list(resnet18(weights=None).children())[:-1],nn.Flatten())
            self.feature_dim = 512
        self.encoder.requires_grad_(not frozen)
        self.head = nn.Sequential(nn.Linear(3*self.feature_dim,64),nn.SiLU(),nn.Dropout(.25),nn.Linear(64,12))
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).reshape(1,3,1,1))
        self.register_buffer('std',torch.tensor([.229,.224,.225]).reshape(1,3,1,1))

    def forward(self,x):
        assert x.dtype == torch.uint8 and x.shape[1:] == (3,8,224,224)
        parts=[]
        for p in x.reshape(-1,1,224,224).split(16):
            rgb=p.float().div(255).repeat(1,3,1,1)
            parts.append(self.encoder((rgb-self.mean)/self.std))
        features=torch.cat(parts).reshape(len(x),3,8,self.feature_dim).mean(2).reshape(len(x),-1)
        return self.head(features).sigmoid()

def run_efficiency():
    assert torch.cuda.is_available(), 'GPU required: enable Kaggle T4 accelerator and rerun this cell.'
    roots=[Path('/kaggle/working')]
    for depth in range(1,5):
        roots += [p.parent for p in Path('/kaggle/input').glob('*/'*depth+'rsna_expert_multislice_224.npz')]
    root=next((p for p in roots if (p/'m3_expanded_comparison/cnn_scratch_seed42_fold0.pt').is_file()),None)
    assert root is not None, 'Attach private Version 11 artifact dataset.'
    OUT.mkdir(parents=True,exist_ok=True)
    # Preserve completed post-training outputs when this draft starts a fresh session.
    for name in ('m3_gradcam','m3_missing_planes'):
        dest=OUT.parent/name
        if not (dest/'final_audit.json').is_file():
            candidates=[p for depth in range(1,5) for p in Path('/kaggle/input').glob('*/'*depth+name+'/final_audit.json')]
            assert candidates, f'Attach Version 13 notebook outputs to preserve {name}'
            shutil.copytree(candidates[0].parent,dest,dirs_exist_ok=True)
    manifest=pd.read_csv(root/'rsna_labeled_manifest.csv',dtype={'StudyInstanceUID':str})
    split=pd.read_csv(root/'rsna_expert_3fold_split.csv',dtype={'StudyInstanceUID':str})
    folds=manifest[['StudyInstanceUID']].merge(split,on='StudyInstanceUID',validate='one_to_one').fold.to_numpy()
    with np.load(root/'rsna_expert_multislice_224.npz',allow_pickle=False) as z:
        images=z['images']; labels=z['labels']
    assert images.shape == (58,3,8,224,224) and images.dtype == np.uint8
    assert np.array_equal(labels,manifest[TARGETS].to_numpy(dtype=np.float32))
    idx=np.flatnonzero(folds==0)[:4]
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    environment={'gpu':torch.cuda.get_device_name(0),'device_index':0,'gpu_total_bytes':torch.cuda.get_device_properties(0).total_memory,'torch':torch.__version__,'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'python':platform.python_version(),'cpu_threads':torch.get_num_threads(),'dtype':'float32','autocast':False,'cudnn_benchmark':False,'cudnn_deterministic':True,'tf32':False}
    protocol={'seed':42,'fold':0,'batch_sizes':[1,4],'rounds':3,'warmup_iterations':10,'timed_iterations_per_round':30,'input_shape_per_study':[3,8,224,224],'input_dtype':'uint8','slice_chunk':16,'scope':'GPU-resident uint8 input through normalization, encoder, mean fusion, head and sigmoid; excludes disk/DICOM decoding and host transfers','memory':'PyTorch process allocated/reserved bytes on cuda:0; peak includes model and resident input; incremental peak subtracts pre-forward allocated baseline; not total device VRAM','study_uids':manifest.iloc[idx].StudyInstanceUID.tolist(),'input_sha256':hashlib.sha256(images[idx].tobytes()).hexdigest()}
    kinds=['cnn_scratch','resnet18_pretrained_frozen']
    raw=[];memory=[];sizes=[];replays=[]
    for round_id in range(3):
        for kind in (kinds if round_id%2==0 else kinds[::-1]):
            gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
            path=root/'m3_expanded_comparison'/f'{kind}_seed42_fold0.pt'
            state=torch.load(path,map_location='cpu',weights_only=False)
            assert state['model']==kind and state['seed']==42 and state['fold']==0
            model=EfficiencyModel(kind)
            model.load_state_dict(state['state_dict'],strict=True);model.eval()
            if round_id==0:
                buf=io.BytesIO();torch.save(model.state_dict(),buf)
                sizes.append({'model':kind,'parameters':sum(p.numel() for p in model.parameters()),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'state_tensor_bytes':sum(t.numel()*t.element_size() for t in model.state_dict().values()),'state_dict_file_bytes':buf.tell(),'original_checkpoint_bytes':path.stat().st_size,'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
            del state
            model=model.to('cuda')
            with torch.inference_mode():
                if round_id==0:
                    expected=pd.read_csv(root/'m3_expanded_comparison'/f'{kind}_seed42_oof_PRIVATE.csv',dtype={'StudyInstanceUID':str})
                    assert expected.StudyInstanceUID.tolist()==manifest.StudyInstanceUID.tolist()
                    replay_x=torch.from_numpy(images[idx].copy()).cuda()
                    got=model(replay_x).cpu().numpy()
                    error=float(np.max(np.abs(got-expected.iloc[idx][TARGETS].to_numpy())))
                    assert np.allclose(got,expected.iloc[idx][TARGETS].to_numpy(),atol=5e-5,rtol=1e-4),error
                    replays.append({'model':kind,'cases':4,'max_absolute_error':error,'passed':True})
                    del replay_x,got
                for batch in (1,4):
                    x=torch.from_numpy(images[idx[:batch]].copy()).cuda()
                    for _ in range(10):
                        result=model(x)
                    del result
                    torch.cuda.synchronize();torch.cuda.empty_cache()
                    base=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
                    for iteration in range(30):
                        torch.cuda.synchronize();start=time.perf_counter_ns()
                        result=model(x)
                        torch.cuda.synchronize();elapsed=(time.perf_counter_ns()-start)/1e6
                        raw.append({'model':kind,'round':round_id,'batch_size':batch,'iteration':iteration,'batch_ms':elapsed,'ms_per_study':elapsed/batch})
                        del result
                    peak=torch.cuda.max_memory_allocated()
                    memory.append({'model':kind,'round':round_id,'batch_size':batch,'baseline_allocated_bytes':base,'peak_allocated_bytes':peak,'incremental_peak_bytes':peak-base,'peak_reserved_bytes':torch.cuda.max_memory_reserved()})
                    del x
            del model
            gc.collect();torch.cuda.empty_cache()
            print('Finished',kind,'round',round_id+1,flush=True)
    raw=pd.DataFrame(raw);mem=pd.DataFrame(memory);size=pd.DataFrame(sizes)
    summaries=[]
    for (kind,batch),g in raw.groupby(['model','batch_size']):
        m=mem[(mem.model==kind)&(mem.batch_size==batch)]
        summaries.append({'model':kind,'batch_size':batch,'samples':len(g),'median_batch_ms':g.batch_ms.median(),'p95_batch_ms':g.batch_ms.quantile(.95),'mean_batch_ms':g.batch_ms.mean(),'std_batch_ms':g.batch_ms.std(),'median_ms_per_study':g.ms_per_study.median(),'studies_per_second':1000*batch/g.batch_ms.mean(),'peak_allocated_MiB':m.peak_allocated_bytes.max()/2**20,'peak_reserved_MiB':m.peak_reserved_bytes.max()/2**20,'incremental_peak_MiB':m.incremental_peak_bytes.max()/2**20})
    summary=pd.DataFrame(summaries).merge(size,on='model',validate='many_to_one')
    assert len(raw)==360 and len(mem)==12 and len(summary)==4
    assert np.isfinite(summary.select_dtypes('number')).all().all()
    for name,frame in [('raw_timings',raw),('memory_runs',mem),('model_sizes',size),('summary',summary)]:
        frame.to_csv(OUT/f'{name}.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    s=summary[summary.batch_size==1].set_index('model').loc[kinds]
    for ax,col,title in zip(axes,['median_batch_ms','state_dict_file_bytes','peak_allocated_MiB'],['Batch 1 latency (ms)','State dictionary size (MiB)','Peak allocated GPU memory (MiB)']):
        values=s[col].to_numpy()/(2**20 if col=='state_dict_file_bytes' else 1)
        bars=ax.bar(['CNN','ResNet18'],values,color=['#4878a8','#e58c45']);ax.set_title(title)
        ax.bar_label(bars,fmt='%.2f');ax.margins(y=.2)
    fig.suptitle('Matched 24-slice MRI inference — '+environment['gpu']);fig.tight_layout()
    fig.savefig(OUT/'efficiency_comparison.png',dpi=170,bbox_inches='tight');plt.show();plt.close(fig)
    audit={'status':'complete','checkpoint_replays':replays,'timing_rows':len(raw),'memory_runs':len(mem),'environment':environment,'protocol':protocol,'limitations':['One GPU and representative seed42/fold0 checkpoints; timing variability is repeated inference, not independent clinical samples.','Preprocessed resident input only; no disk loading, DICOM decoding or CPU/GPU transfer in timing.','Model size is standardized state_dict serialization, not the larger training checkpoint with metadata.','Frozen ResNet18 encoder still participates fully in inference and total parameter count.','GPU memory is PyTorch process allocator memory, not whole-device VRAM.']}
    (OUT/'completion.json').write_text(json.dumps(audit,indent=2))
    print(summary.to_string(index=False));print('PASS: matched-input efficiency benchmark and both held-out checkpoint replays.')
    return audit

if __name__=='__main__':
    efficiency_audit=run_efficiency()
