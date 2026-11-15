"""Read-only metric/config audit. No training, inference, or full checkpoint reread."""
from pathlib import Path
import csv
import hashlib
import json
import math
import re
import statistics
import datetime

P=Path('/home/zyf/Desktop/compara_model/segdino')
R=P/'五折/模块内部消融/新消融沙盒'
OUT=R/'最终内部消融核查_20261111'
DATASETS=['BUSI','DDTI','UDIAT','TN3K']
GROUPS=['Full','C1','C2','C3','M1','M2','D1','D2','K0','K10']

def read(p):return json.loads(p.read_text())
def mean(v):return statistics.mean(v)

def main():
    OUT.mkdir(exist_ok=True)
    raw={};issues=[];checks=[];foldrows=[]
    for group in GROUPS:
        raw[group]={}
        for ds in DATASETS:
            raw[group][ds]=[]
            for i in range(5):
                if group=='Full':
                    base=P/'五折/results/v1v2v3'/ds
                    folders=[x for x in base.iterdir() if x.is_dir() and re.fullmatch('fold%d(?:_%s)?'%(i,ds),x.name)]
                    assert len(folders)==1,(group,ds,i,folders)
                    fold=folders[0];summaries=list(fold.rglob('summary.json'))
                else:
                    fold=R/group/'result'/ds/('fold%d'%i)
                    summaries=list((fold/'results').glob('*/summary.json'))
                assert len(summaries)==1,(group,ds,i,summaries)
                sp=summaries[0];s=read(sp)
                cp=fold/'runs/experiment_config.json'
                cfg=s.get('experiment_config') or read(cp)
                ck=fold/'runs/ckpts/best.pth'
                assert ck.exists() and ck.stat().st_size>1000000,(group,ds,i,'missing ckpt')
                marker=fold/'runs/TRAIN_COMPLETE.json'
                marker_ok=marker.exists() and read(marker).get('epochs')==50
                # Legacy formal runs may use DONE.json + epoch summaries.
                ep=fold/'runs/epoch_summary.jsonl'
                epochs=[json.loads(x)['epoch'] for x in ep.read_text().splitlines() if x.strip()] if ep.exists() else []
                full50=marker_ok or (epochs and max(epochs)==50)
                assert full50,(group,ds,i,'not 50 epochs')
                data=P/'五折/splits_folds'/ds/('%s_fold%d'%(ds,i))
                assert cfg['dataset']==ds and cfg['data_root']==str(data),(group,ds,i,'wrong data')
                assert cfg['input_size']==[256,256] and cfg['mode']=='unfrozen'
                assert cfg['experiment_mode']=='on'
                expected_mrf={'mode':'gn','dilations':None} if group=='M1' else {
                    'mode':'mrf','dilations':[1,1,1] if group=='M2' else [1,2,3]}
                assert cfg['mrf']==expected_mrf,(group,ds,i,'wrong MRF')
                strength=0.0 if group=='K0' else .10 if group=='K10' else .05
                assert cfg['candidate']['strength']==strength,(group,ds,i,'wrong strength')
                expected_cfg={};exec((P/'五折/code/v1v2v3/candidate_config.py' if group=='Full' else R/group/'candidate_config.py').read_text(),expected_cfg)
                assert cfg['variant']==expected_cfg['CANDIDATE_ID']
                with (sp.parent/'test_metrics.csv').open(encoding='utf-8-sig',newline='') as f:
                    rows=list(csv.DictReader(f))
                ids=[r['id'] for r in rows];assert len(ids)==len(set(ids))==s['n']
                # Formal CSV can contain extra columns but no MEAN pseudo-case.
                cases={r['id']:{'dice':float(r['dice']),'iou':float(r['iou']),
                               'hd95':float(r['hd95']),'empty':int(r['empty_prediction'])} for r in rows}
                for field in ['dice','iou']:
                    assert all(0<=c[field]<=1 for c in cases.values())
                    assert abs(mean([c[field] for c in cases.values()])-s[field])<1e-10
                finite=[c['hd95'] for c in cases.values() if math.isfinite(c['hd95'])]
                assert abs(mean(finite)-s['hd95_finite_mean'])<1e-8
                assert len(rows)-len(finite)==s['hd95_inf_count']
                assert sum(c['empty'] for c in cases.values())==s['empty_prediction_count']
                assert s['checkpoint_sha256'][:12] in sp.parent.name
                # Case-ID membership against the actual current split list.
                exts={'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}
                actual={x.stem for x in (data/ds/'test/img').rglob('*') if x.suffix.lower() in exts}
                assert actual==set(cases),(group,ds,i,'test IDs mismatch')
                if group!='Full':assert set(cases)==set(raw['Full'][ds][i]['cases'])
                envp=fold/'runs/environment.json';env=read(envp) if envp.exists() else {}
                recorded_path_valid=Path(s['checkpoint_path']).exists()
                record={'group':group,'dataset':ds,'fold':i,'n':s['n'],'dice':s['dice'],'iou':s['iou'],
                    'hd95_finite_mean':s['hd95_finite_mean'],'empty':s['empty_prediction_count'],
                    'inf':s['hd95_inf_count'],'checkpoint_epoch':s['checkpoint_epoch'],
                    'checkpoint_val_dice':s['checkpoint_val_dice'],'checkpoint_sha256_recorded':s['checkpoint_sha256'],
                    'checkpoint_resolved':str(ck),'checkpoint_old_path_exists':recorded_path_valid,
                    'checkpoint_bytes':ck.stat().st_size,'summary_path':str(sp),
                    'config_id':cfg['variant'],'mrf':cfg['mrf'],'strength':strength,
                    'trainable':env.get('trainable'),'environment_seed':env.get('seed'),
                    'cases':cases}
                raw[group][ds].append(record)
                foldrows.append({k:v for k,v in record.items() if k not in ('cases','mrf')})
    aggregate={};comparisons={}
    for group in GROUPS:
        aggregate[group]={};comparisons[group]={}
        for ds in DATASETS:
            rows=raw[group][ds]
            a={k+'_mean':mean([r[k] for r in rows]) for k in ['dice','iou','hd95_finite_mean']}
            a.update({k+'_sample_std':statistics.stdev([r[k] for r in rows]) for k in ['dice','iou','hd95_finite_mean']})
            a['empty_sum']=sum(r['empty'] for r in rows);a['inf_sum']=sum(r['inf'] for r in rows)
            a['parameter_counts']=sorted(set(r['trainable'] for r in rows if r['trainable'] is not None))
            aggregate[group][ds]=a
            if group=='Full':continue
            deltas=[raw['Full'][ds][i]['dice']-rows[i]['dice'] for i in range(5)]
            base=aggregate['Full'][ds]
            comparisons[group][ds]={'full_minus_variant_dice_pp':100*mean(deltas),
                'full_minus_variant_iou_pp':100*(base['iou_mean']-a['iou_mean']),
                'full_minus_variant_hd95':base['hd95_finite_mean_mean']-a['hd95_finite_mean_mean'],
                'fold_dice_deltas_pp':[100*x for x in deltas],
                'folds_full_better':sum(x>0 for x in deltas),'folds_full_worse':sum(x<0 for x in deltas)}
    # Paired fixed-weight case-bootstrap. TN3K repeats the same official cases:
    # average the five model deltas per case before resampling, NOT 3070 independent cases.
    import numpy as np
    rng=np.random.default_rng(20261111)
    for group in GROUPS[1:]:
        for ds in DATASETS:
            arrays=[]
            for i in range(5):
                a=raw['Full'][ds][i]['cases'];b=raw[group][ds][i]['cases']
                ids=sorted(a)
                arrays.append(np.array([a[x]['dice']-b[x]['dice'] for x in ids]))
            if ds=='TN3K':
                arrays=[np.stack(arrays).mean(0)]
            draws=np.zeros(5000)
            for arr in arrays:
                draws+=arr[rng.integers(0,len(arr),size=(5000,len(arr)))].mean(1)/len(arrays)
            ci=np.quantile(draws,[.025,.975])*100
            comparisons[group][ds]['conditional_case_bootstrap95_pp']=ci.tolist()
            comparisons[group][ds]['bootstrap_scope']='fixed models; no training randomness; equal-fold mean; TN3K models averaged within case'
    payload={'date':datetime.datetime.now().isoformat(),'groups':GROUPS,'datasets':DATASETS,
             'audit':'200 summaries/CSV/configs/paths checked; no new inference, no full checkpoint rehash',
             'aggregate':aggregate,'comparisons':comparisons,
             'folds':foldrows,'raw_cases':raw}
    (OUT/'audit_metrics.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2))
    fields=list(foldrows[0])
    with (OUT/'fold_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(foldrows)
    short={'date':payload['date'],'aggregate':aggregate,'comparisons':comparisons,
           'summary_count':len(foldrows),'test_IDs_and_metric_consistency_passed':True,
           'all_50_epochs_passed':True,
           'formal_old_checkpoint_paths_missing':sum(not r['checkpoint_old_path_exists'] for r in foldrows if r['group']=='Full')}
    (OUT/'summary.json').write_text(json.dumps(short,ensure_ascii=False,indent=2))
    print(json.dumps(short,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

