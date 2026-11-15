
"""Dynamic pool, independent output dirs, no deletion or silent partial restarts."""
import argparse,fcntl,hashlib,json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PROJECT=Path('/home/zyf/Desktop/compara_model/segdino')
PY='/home/zyf/anaconda3/envs/segdino310/bin/python'
ASSETS=Path('/home/zyf/Desktop/code/model_compare/segdino-main')
DATASETS=['BUSI','DDTI','UDIAT','TN3K']
def read(p): return json.loads(p.read_text())
def atomic(p,v):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2));t.replace(p)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def identity(out, expected):
    """Validate identity without loading a 90MB checkpoint per scheduling poll."""
    cfg=read(out/'runs/experiment_config.json')
    ds=out.parent.name; fold=out.name
    data=PROJECT/'五折/splits_folds'/ds/('%s_%s'%(ds,fold))
    strength=0.0 if expected=='K0_strength0' else 0.10 if expected.startswith('K10_') else 0.05
    assert cfg['variant']==expected, 'wrong variant'
    assert cfg['dataset']==ds and cfg['data_root']==str(data), 'wrong dataset/fold'
    assert cfg['mode']=='unfrozen' and cfg['experiment_mode']=='on', 'wrong mode'
    assert cfg['input_size']==[256,256] and cfg['dino_size']=='s', 'wrong encoder/input'
    assert cfg['mrf']=={'mode':'mrf','dilations':[1,2,3]}, 'wrong MRF setting'
    assert cfg['mask_ext']=={'DDTI':'.PNG','TN3K':'.jpg'}.get(ds,'.png'), 'wrong mask suffix'
    if expected=='R4_ODTSA_ConvStem':
        assert cfg['candidate']['kind']=='ConvStem', 'wrong projection'
    elif expected=='R8_ODTSA_MultiScale':
        assert cfg['candidate']['kind']=='MultiScalePatchEmbed', 'wrong projection'
    else:
        assert cfg['candidate']['strength']==strength, 'wrong candidate strength'
    return cfg

def complete(out,expected):
    marker=out/'runs/TRAIN_COMPLETE.json'; ck=out/'runs/ckpts/best.pth'
    summaries=list((out/'results').glob('*/summary.json'))
    if not marker.exists() or not ck.exists() or len(summaries)!=1:return False
    try:
        m=read(marker);s=read(summaries[0]);cfg=identity(out,expected)
        ds=cfg['dataset'];data=Path(cfg['data_root'])/ds/'test/img'
        image_ids={p.stem for p in data.rglob('*') if p.suffix.lower() in ('.png','.jpg','.jpeg','.bmp','.tif','.tiff')}
        import csv,math
        with (summaries[0].parent/'test_metrics.csv').open(encoding='utf-8-sig') as f:
            rows=list(csv.DictReader(f))
        ids=[x['id'] for x in rows]
        assert len(ids)==len(set(ids)) and set(ids)==image_ids, 'test IDs mismatch'
        assert s['variant']==expected and s['dataset']==ds and s['mode']=='on', 'wrong summary identity'
        assert s['n']==len(rows), 'wrong test sample count'
        for field in ('dice','iou'):
            vals=[float(x[field]) for x in rows]
            assert all(math.isfinite(v) and 0<=v<=1 for v in vals), 'invalid score'
            assert abs(sum(vals)/len(vals)-s[field])<1e-10, 'CSV/summary mismatch'
        return m.get('epochs')==50 and s['checkpoint_sha256']==sha(ck)
    except (KeyError,ValueError,OSError,AssertionError) as e:
        print('[INVALID RESULT]',str(out),str(e),flush=True)
        return False

_DATA_PREFLIGHT_CACHE=set()
def preflight_data(data,ds):
    key=(str(data),ds)
    if key in _DATA_PREFLIGHT_CACHE:return
    exts={'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}
    suffix={'DDTI':'.PNG','TN3K':'.jpg'}.get(ds,'.png')
    # Match the dataset loader's os.walk semantics; enumerate names once instead
    # of random-stat-ing every mask for every replacement model.
    for split in ('train','val','test'):
        root=data/ds/split
        imgroot=root/'img';maskroot=root/'mask'
        images=[(Path(cur).relative_to(imgroot)/name) for cur,dirs,files in os.walk(imgroot)
                for name in files if Path(name).suffix.lower() in exts]
        masks={(Path(cur).relative_to(maskroot)/name) for cur,dirs,files in os.walk(maskroot)
               for name in files}
        if not images:raise RuntimeError('Missing/empty data: '+str(root))
        for image in images:
            if image.with_suffix(suffix) not in masks:
                raise FileNotFoundError(str(maskroot/image.with_suffix(suffix)))
    _DATA_PREFLIGHT_CACHE.add(key)

def main():
    specs=read(ROOT/'experiments.json')
    ap=argparse.ArgumentParser()
    ap.add_argument('--sandboxes',nargs='+',choices=list(specs),default=list(specs))
    ap.add_argument('--datasets',nargs='+',choices=DATASETS,default=DATASETS)
    ap.add_argument('--folds',nargs='+',type=int,choices=range(5),default=list(range(5)))
    ap.add_argument('--channels',type=int,default=6)
    ap.add_argument('--dry-run',action='store_true')
    ap.add_argument('--reuse-only',action='store_true')
    args=ap.parse_args()
    if args.reuse_only and any(not specs[n]['reuse_source'] for n in args.sandboxes):
        ap.error('--reuse-only accepts only R3/R6; no training will start')
    for values in (args.sandboxes,args.datasets,args.folds):
        if len(values)!=len(set(values)):ap.error('Repeated sandbox/dataset/fold arguments are not allowed')
    if not 1<=args.channels<=6:ap.error('channels must be 1..6')
    locks=[]
    if not args.dry_run:
        for name in sorted(args.sandboxes):
            f=(ROOT/name/'queue.lock').open('a')
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise SystemExit('Already running: '+name)
            locks.append(f)
    todo=[]; reused=[];skipped=[];blocked=[]
    for name in args.sandboxes:
        spec=specs[name];sb=ROOT/name
        for ds in args.datasets:
            for fold in args.folds:
                out=sb/'result'/ds/('fold%d'%fold)
                jid='%s/%s/fold%d'%(name,ds,fold)
                if spec['reuse_source']:
                    src=Path(spec['reuse_source'])/ds/('fold%d'%fold)
                    if complete(src,spec['expected_id']):
                        reused.append(jid)
                        if not args.dry_run:
                            out.mkdir(parents=True,exist_ok=True)
                            atomic(out/'reuse_manifest.json',{'source':str(src),'summary':str(next((src/'results').glob('*/summary.json'))),
                                'checkpoint':str(src/'runs/ckpts/best.pth'),'checkpoint_sha256':sha(src/'runs/ckpts/best.pth'),
                                'note':'references original result; no copied or fabricated training'})
                        continue
                    if args.reuse_only:
                        blocked.append(jid+': source incomplete');continue
                if complete(out,spec['expected_id']):skipped.append(jid);continue
                train_ok=(out/'runs/TRAIN_COMPLETE.json').exists() and (out/'runs/ckpts/best.pth').exists()
                if train_ok:
                    try:
                        identity(out,spec['expected_id'])
                        assert read(out/'runs/TRAIN_COMPLETE.json').get('epochs')==50
                    except (OSError,KeyError,AssertionError,ValueError):
                        blocked.append(jid+': completed training identity invalid');continue
                if (out/'results').exists() and not complete(out,spec['expected_id']):
                    blocked.append(jid+': partial/stale test results; inspect before retesting');continue
                if not train_ok and (out/'runs').exists():
                    blocked.append(jid+': partial output; archive manually before restart');continue
                data=PROJECT/'五折/splits_folds'/ds/('%s_fold%d'%(ds,fold))
                preflight_data(data,ds)
                common=['--data_dir',str(data),'--dataset',ds,'--repo_dir',str(ASSETS/'dinov3'),
                    '--dino_ckpt',str(ASSETS/'web_pth/dinov3_vits16_pretrain.pth'),
                    '--input_h','256','--input_w','256','--img_dir_name','img','--label_dir_name','mask',
                    '--mask_ext',{'DDTI':'.PNG','TN3K':'.jpg'}.get(ds,'.png'),'--dino_size','s',
                    '--mode','unfrozen','--experiment_mode','on','--candidate_strength',spec['strength'],'--num_workers','4']
                train=[PY,'-u',str(sb/'train_fast.py'),*common,'--epochs','50','--batch_size','4',
                    '--lr','1e-4','--weight_decay','1e-4','--seed','42','--save_dir',str(out/'runs')]
                test=[PY,'-u',str(sb/'test_fast.py'),*common,'--batch_size','1','--candidate_eval_mode','on',
                    '--ckpt',str(out/'runs/ckpts/best.pth'),'--save_root',str(out/'results')]
                todo.append({'id':jid,'name':name,'out':str(out),'cwd':str(sb),'train':train,'test':test,
                             'stage':'test' if train_ok else 'train'})
    plan={'time':time.time(),'pending':todo,'reused':reused,'skipped':skipped,'blocked':blocked}
    print(json.dumps(plan,ensure_ascii=False,indent=2),flush=True)
    if args.dry_run:return
    atomic(ROOT/'last_plan.json',plan)
    if blocked:raise SystemExit('Blocked partial/incomplete jobs; nothing launched')
    active=[];done=[];failed=[]
    env=dict(os.environ,MRF_MODE='mrf',MRF_DIL='1,2,3',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    try:
        while todo or active:
            for a in active[:]:
                rc=a['proc'].poll()
                if rc is None:continue
                active.remove(a);a['handle'].close();j=a['job']
                ok=rc==0 and ((Path(j['out'])/'runs/TRAIN_COMPLETE.json').exists() if j['stage']=='train'
                    else complete(Path(j['out']),specs[j['name']]['expected_id']))
                if not ok:failed.append({'id':j['id'],'stage':j['stage'],'rc':rc});continue
                if j['stage']=='train':j['stage']='test';todo.insert(0,j)
                else:done.append(j['id'])
                print('[DONE]',j['id'],flush=True)
            while todo and len(active)<args.channels:
                j=todo.pop(0);out=Path(j['out']);(out/'logs').mkdir(parents=True,exist_ok=True)
                handle=(out/'logs'/(j['stage']+'.log')).open('w')
                p=subprocess.Popen(j[j['stage']],cwd=j['cwd'],env=env,stdin=subprocess.DEVNULL,stdout=handle,stderr=subprocess.STDOUT,
                    pass_fds=tuple(f.fileno() for f in locks))
                active.append({'job':j,'proc':p,'handle':handle})
                print('[START]',j['id'],j['stage'],p.pid,flush=True)
            state={'updated':time.time(),'active':[{'id':a['job']['id'],'stage':a['job']['stage'],'pid':a['proc'].pid} for a in active],
                   'pending':len(todo),'done':done,'failed':failed,'reused':reused}
            atomic(ROOT/('status_'+('_'.join(args.sandboxes))+'.json'),state)
            time.sleep(3)
    except KeyboardInterrupt:
        print('Queue interrupted; children may still run. Inspect processes before restarting.',flush=True)
        raise
    if failed:raise SystemExit('Failures: '+str(failed))
if __name__=='__main__':main()
