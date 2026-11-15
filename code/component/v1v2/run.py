"""Fixed-combination ablation: preview four datasets x five folds; explicit execution only."""
from pathlib import Path
import argparse,csv,fcntl,hashlib,json,math,os,re,socket,statistics,subprocess,sys,time
from combination import COMBINATION,EXPECTED_MRF_MODE,ENABLE_MRF,ENABLE_LGA

ROOT=Path(__file__).resolve().parent
PROJECT=Path('/home/zyf/Desktop/compara_model/segdino')
ASSETS=Path('/home/zyf/Desktop/code/model_compare/segdino-main')
EXTENSIONS={'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');t.replace(p)

def data_manifest(data,ds,mask_ext):
    result={}
    for split in ['train','val','test']:
        image=data/ds/split/'img';mask=data/ds/split/'mask'
        if not image.is_dir() or not mask.is_dir():raise FileNotFoundError(image)
        pairs=[];ids=[]
        for ip in sorted(p for p in image.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS):
            mp=(mask/ip.relative_to(image)).with_suffix(mask_ext)
            if not mp.is_file():raise FileNotFoundError(mp)
            ids.append(ip.stem)
            pairs.append([str(ip.relative_to(image)),str(mp.relative_to(mask)),ip.stat().st_size,ip.stat().st_mtime_ns,mp.stat().st_size,mp.stat().st_mtime_ns])
        if not ids or len(set(ids))!=len(ids):raise RuntimeError(f'Empty or repeated {ds}/{split} IDs')
        result[split]={'n':len(ids),'ids':ids,'pair_names_sizes_mtimes_sha256':hashlib.sha256(json.dumps(pairs,ensure_ascii=False).encode()).hexdigest()}
    if ds=='TN3K' and result['test']['n']!=614:raise RuntimeError('TN3K official test must contain 614 images')
    return result

def lock_run(runroot):
    runroot.mkdir(parents=True,exist_ok=True)
    handle=(runroot/'RUNNING.lock').open('a+',encoding='utf-8')
    try:fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close();raise RuntimeError('Another controller holds this run lock')
    handle.seek(0);previous=handle.read().strip()
    if previous:
        try:
            old=json.loads(previous)
            if isinstance(old,int):old={'pid':old}
        except Exception:
            handle.close();raise RuntimeError('Unrecognized previous lock record; inspect it before retry')
        if old.get('host') not in [None,socket.gethostname()]:
            handle.close();raise RuntimeError('Lock belongs to another host; refusing to infer its process state')
        pid=old.get('pid')
        if pid and not old.get('released') and pid!=os.getpid():
            try:os.kill(int(pid),0);alive=True
            except ProcessLookupError:alive=False
            except PermissionError:alive=True
            if alive:
                handle.close();raise RuntimeError(f'Previous controller PID {pid} is still alive')
        write(runroot/'previous_lock.json',{'previous_record':previous,'checked_at':time.time()})
    handle.seek(0);handle.truncate();handle.write(json.dumps({'pid':os.getpid(),'host':socket.gethostname(),'released':False,'start':time.time()}));handle.flush();os.fsync(handle.fileno())
    return handle

def unlock_run(handle):
    handle.seek(0);handle.truncate();handle.write(json.dumps({'pid':os.getpid(),'released':True,'end':time.time()}));handle.flush();os.fsync(handle.fileno())
    fcntl.flock(handle.fileno(),fcntl.LOCK_UN);handle.close()

def validate_training(job,record):
    q=Path(job['output']);cp=q/'runs/ckpts/best.pth'
    if record.get('fingerprint')!=job['fingerprint'] or not cp.is_file() or record.get('checkpoint_sha256')!=sha(cp):
        raise RuntimeError(f'Training provenance/hash mismatch: {q}')
    complete=json.loads((q/'runs/TRAIN_COMPLETE.json').read_text())
    if complete.get('epochs')!=50:raise RuntimeError('Incomplete training cannot be treated as done')

def validate_test(job,summary_path,checkpoint_sha):
    q=Path(job['output']);f=Path(summary_path).resolve();s=json.loads(f.read_text())
    if not f.is_relative_to(q.resolve()):raise RuntimeError('Test summary points outside this job')
    if s.get('candidate_eval_mode')!='on' or s.get('state_unchanged') is not True or s.get('checkpoint_sha256')!=checkpoint_sha:
        raise RuntimeError('Wrong test mode, mutated state or checkpoint mismatch')
    cfg=json.loads((q/'runs/experiment_config.json').read_text())
    if s.get('experiment_config')!=cfg or cfg.get('combination')!=COMBINATION:
        raise RuntimeError('Test/training configuration mismatch')
    if cfg.get('module_switches')!={'mrf':ENABLE_MRF,'adaptive_dense_tokens':True,'lga':ENABLE_LGA}:
        raise RuntimeError('Wrong module switches')
    with (f.parent/'test_metrics.csv').open(encoding='utf-8-sig',newline='') as handle:rr=list(csv.DictReader(handle))
    ids=[r['id'] for r in rr]
    expected=job['split_manifest']['test']
    if len(ids)!=expected['n'] or len(set(ids))!=len(ids) or set(ids)!=set(expected['ids']) or s['n']!=len(ids):
        raise RuntimeError('Test case set/count mismatch')
    for metric in ['dice','iou']:
        vals=[float(r[metric]) for r in rr]
        if any(not math.isfinite(v) or not 0<=v<=1 for v in vals) or abs(statistics.mean(vals)-s[metric])>1e-8:
            raise RuntimeError('CSV/summary metric mismatch')
    hd=[float(r['hd95']) for r in rr]
    if any(math.isnan(v) or v<0 for v in hd):raise RuntimeError('Invalid HD95')
    finite=[v for v in hd if math.isfinite(v)]
    inf=len(hd)-len(finite)
    if inf!=s['hd95_inf_count'] or sum(int(r['empty_prediction']) for r in rr)!=s['empty_prediction_count']:
        raise RuntimeError('Invalid empty/inf counters')
    if finite and not math.isclose(statistics.mean(finite),s['hd95_finite_mean'],abs_tol=1e-8):raise RuntimeError('HD95 summary mismatch')
    if not finite and s['hd95_finite_mean'] is not None:raise RuntimeError('All-inf HD95 must report no finite mean')
    return s

def run_test(job,env):
    q=Path(job['output']);cp=q/'runs/ckpts/best.pth';checkpoint_sha=sha(cp)
    marker=q/'TEST_DONE.json'
    if marker.exists():
        done=json.loads(marker.read_text())
        if done['fingerprint']!=job['fingerprint']:raise RuntimeError('Test fingerprint mismatch')
        validate_test(job,done['summary'],checkpoint_sha);return done
    # Partial evaluation attempts are preserved. --resume starts a separate attempt,
    # never retrains a successfully completed training and never overwrites a CSV.
    k=1
    while (q/f'test_attempt{k:03d}').exists():k+=1
    out=q/f'test_attempt{k:03d}';out.mkdir()
    train=job['command'];cmd=[sys.executable,'-u',str(ROOT/'test_segdino.py')]
    for key in ['--data_dir','--dataset','--repo_dir','--dino_ckpt','--input_h','--input_w','--img_dir_name','--label_dir_name','--mask_ext','--dino_size','--mode','--experiment_mode','--candidate_strength']:
        cmd += [key,train[train.index(key)+1]]
    cmd+=['--batch_size','1','--num_workers','2','--candidate_eval_mode','on','--ckpt',str(cp),'--save_root',str(out)]
    with (out/'test.log').open('x') as log:
        rc=subprocess.run(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT).returncode
    if rc:
        write(out/'FAILED.json',{'stage':'test','returncode':rc});raise RuntimeError(f'Test failed: {out}/test.log; resume will preserve this attempt')
    files=list(out.glob('*/summary.json'))
    if len(files)!=1:raise RuntimeError('Test did not write exactly one summary')
    validate_test(job,files[0],checkpoint_sha)
    done={'fingerprint':job['fingerprint'],'checkpoint_sha256':checkpoint_sha,'summary':str(files[0]),'test_evaluated':True}
    write(marker,done);write(q/'DONE.json',done);return done

def summarize(jobs,runroot):
    rows=[]
    for job in jobs:
        q=Path(job['output']);d=json.loads((q/'TEST_DONE.json').read_text());s=validate_test(job,d['summary'],sha(q/'runs/ckpts/best.pth'))
        rows.append({'dataset':job['dataset'],'fold':job['fold'],'summary':d['summary'],**{k:s[k] for k in ['n','dice','iou','hd95_finite_mean','empty_prediction_count','hd95_inf_count']}})
    summaries={}
    for ds in dict.fromkeys(j['dataset'] for j in jobs):
        rr=[r for r in rows if r['dataset']==ds];z={}
        for metric in ['dice','iou','hd95_finite_mean']:
            vals=[r[metric] for r in rr if r[metric] is not None]
            prefix='hd95_finite_fold' if metric=='hd95_finite_mean' else metric
            z[prefix+'_mean']=statistics.mean(vals) if vals else None
            z[prefix+'_std_sample']=statistics.stdev(vals) if len(vals)>1 else None
        z['empty_counts']=[r['empty_prediction_count'] for r in rr];z['inf_counts']=[r['hd95_inf_count'] for r in rr]
        z['test_n']=[r['n'] for r in rr];summaries[ds]=z
    write(runroot/'all_results.json',{'combination':COMBINATION,'rows':rows,'summary':summaries,
      'protocol':'BUSI/DDTI/UDIAT held-out test folds; TN3K five trained models on same official 614 test; SD across models/folds, not across cases. HD95 finite-only model means and inf counts reported separately.'})
    with (runroot/'all_fold_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return summaries

def make_jobs(a,hashes):
    jobs=[];runroot=ROOT/'result'/a.run_name
    if not (ASSETS/'dinov3/hubconf.py').is_file() or not (ASSETS/'web_pth/dinov3_vits16_pretrain.pth').is_file():
        raise FileNotFoundError('DINOv3 repo or pretrained weights missing')
    for fold in a.folds:
        for ds in a.datasets:
            data=PROJECT/'五折/splits_folds'/ds/f'{ds}_fold{fold}';q=runroot/ds/f'fold{fold}'
            ext={'DDTI':'.PNG','TN3K':'.jpg'}.get(ds,'.png')
            manifest=data_manifest(data,ds,ext)
            cmd=[sys.executable,'-u',str(ROOT/'train_segdino.py'),'--data_dir',str(data),'--dataset',ds,
               '--repo_dir',str(ASSETS/'dinov3'),'--dino_ckpt',str(ASSETS/'web_pth/dinov3_vits16_pretrain.pth'),
               '--input_h','256','--input_w','256','--img_dir_name','img','--label_dir_name','mask',
               '--mask_ext',ext,'--dino_size','s','--mode','unfrozen','--experiment_mode','on',
               '--epochs','50','--batch_size','4','--lr','1e-4','--weight_decay','1e-4','--seed','42',
               '--num_workers','4','--probe_images','8','--trace_every',str(a.trace_every),
               '--candidate_strength','0.05','--save_dir',str(q/'runs')]
            j={'combination':COMBINATION,'dataset':ds,'fold':fold,'output':str(q),'command':cmd,
               'code_sha256':hashes,'split_manifest':manifest}
            j['fingerprint']=hashlib.sha256(json.dumps(j,sort_keys=True).encode()).hexdigest();jobs.append(j)
    return jobs,runroot

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--datasets',nargs='+',choices=['BUSI','DDTI','UDIAT','TN3K'],default=['BUSI','DDTI','UDIAT','TN3K'])
    p.add_argument('--folds',nargs='+',type=int,default=[0,1,2,3,4]);p.add_argument('--max_parallel',type=int,default=2)
    p.add_argument('--min_free_mb',type=int,default=4000);p.add_argument('--run_name',default='seed42_5fold')
    p.add_argument('--trace_every',type=int,default=1);a=p.parse_args()
    if not re.fullmatch('[A-Za-z0-9_.-]+',a.run_name) or a.run_name in ['.','..']:p.error('invalid run_name')
    if any(k not in range(5) for k in a.folds) or len(set(a.folds))!=len(a.folds) or len(set(a.datasets))!=len(a.datasets):p.error('invalid/duplicate folds or datasets')
    if not 1<=a.max_parallel<=8 or a.min_free_mb<2000 or a.trace_every<1:p.error('invalid concurrency, memory or trace interval')
    hashes={f.name:sha(f) for f in ROOT.glob('*.py')}
    jobs,runroot=make_jobs(a,hashes)
    print(json.dumps({'combination':COMBINATION,'training_jobs':len(jobs),'test_jobs':len(jobs),
          'max_parallel':a.max_parallel,'runroot':str(runroot),'execute':a.execute,
          'jobs':jobs},ensure_ascii=False,indent=2),flush=True)
    if not a.execute:return
    report=json.loads((ROOT/'verification_report.json').read_text())
    if report.get('status')!='READY' or report['code_sha256']!=hashes:raise RuntimeError('Missing/stale full verification')
    for ds in ['BUSI','DDTI']:
        marker=ROOT/'result/_verification'/('smoke_'+ds)/'SMOKE_PASSED.json'
        if not marker.is_file() or json.loads(marker.read_text()).get('passed') is not True:raise RuntimeError('End-to-end smoke not passed')
    pending=[];complete=[]
    for job in jobs:
        q=Path(job['output'])
        if q.exists():
            if not a.resume:raise FileExistsError(f'Refusing overwrite: {q}; use --resume for completed training')
            marker=q/'TRAIN_DONE.json'
            if not marker.exists():raise RuntimeError(f'Incomplete training is preserved: {q}; use a new run_name, no silent epoch restart')
            validate_training(job,json.loads(marker.read_text()));complete.append(job)
        else:pending.append(job)
    lock=lock_run(runroot);active=[];failed=False
    env=dict(os.environ,MRF_MODE=EXPECTED_MRF_MODE,MRF_DIL='1,2,3',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    try:
        write(runroot/'plan.json',{'jobs':jobs,'max_parallel':a.max_parallel,'trace_every':a.trace_every})
        while active or pending and not failed:
            while pending and len(active)<a.max_parallel and not failed:
                free=int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=10).strip())
                if free<a.min_free_mb:break
                j=pending.pop(0);q=Path(j['output']);q.mkdir(parents=True);write(q/'job.json',j)
                log=(q/'train.log').open('x');proc=subprocess.Popen(j['command'],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                active.append((j,proc,log,time.time()));print('[START]',j['dataset'],j['fold'],proc.pid,flush=True);time.sleep(15)
            for item in active[:]:
                j,proc,log,start=item;rc=proc.poll()
                if rc is None:continue
                log.close();q=Path(j['output']);cp=q/'runs/ckpts/best.pth'
                okay=rc==0 and cp.is_file() and (q/'runs/TRAIN_COMPLETE.json').is_file()
                rec={'fingerprint':j['fingerprint'],'dataset':j['dataset'],'fold':j['fold'],'returncode':rc,'elapsed_seconds':time.time()-start,'test_evaluated':False}
                if okay:
                    rec['checkpoint_sha256']=sha(cp);validate_training(j,rec);write(q/'TRAIN_DONE.json',rec);complete.append(j)
                else:failed=True;write(q/'FAILED.json',rec)
                active.remove(item);print('[TRAIN DONE]' if okay else '[FAILED]',j['dataset'],j['fold'],rc,flush=True)
            write(runroot/'status.json',{'stage':'training','pid':os.getpid(),'pending':len(pending),'failed':failed,
               'active':[{'dataset':j['dataset'],'fold':j['fold'],'pid':proc.pid} for j,proc,log,start in active],'training_complete':len(complete)})
            if active or pending and not failed:time.sleep(5)
        if failed:raise RuntimeError('Training failed; inspect logs; batch size and training recipe unchanged')
        for j in jobs:
            write(runroot/'status.json',{'stage':'testing','dataset':j['dataset'],'fold':j['fold'],'pid':os.getpid()})
            run_test(j,env);print('[TEST DONE]',j['dataset'],j['fold'],flush=True)
        summary=summarize(jobs,runroot)
        write(runroot/'ALL_COMPLETE.json',{'time':time.time(),'training_jobs':len(jobs),'test_jobs':len(jobs)})
        write(runroot/'status.json',{'stage':'complete','failed':False,'active':[],'pending':0})
        print('[ALL COMPLETE]',json.dumps(summary),flush=True)
    except Exception as e:
        write(runroot/'CONTROLLER_FAILED.json',{'time':time.time(),'error':repr(e),'active_pids':[proc.pid for j,proc,log,start in active]})
        raise
    finally:
        # An unexpected controller error never pretends the children have stopped.
        if active:
            for j,proc,log,start in active:proc.wait();log.close()
        unlock_run(lock)

if __name__=='__main__':main()
