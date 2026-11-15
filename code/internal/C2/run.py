"""Dry-run by default. Default: BUSI/DDTI fold0, two independent full trainings."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time,re
ROOT=Path(__file__).resolve().parent
PROJECT=Path('/home/zyf/Desktop/compara_model/segdino')
ASSETS=Path('/home/zyf/Desktop/code/model_compare/segdino-main')


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--datasets',nargs='+',default=['BUSI','DDTI'],choices=['BUSI','DDTI'])
    p.add_argument('--folds',nargs='+',type=int,default=[0]);p.add_argument('--max_parallel',type=int,default=2)
    p.add_argument('--min_free_mb',type=int,default=4000);p.add_argument('--run_name',default='seed42_fold0_localfix')
    a=p.parse_args()
    if not re.fullmatch('[A-Za-z0-9_.-]+',a.run_name) or a.run_name in ['.','..']:p.error('invalid run name')
    if any(f not in range(5) for f in a.folds) or len(set(a.folds))!=len(a.folds) or len(set(a.datasets))!=len(a.datasets):p.error('invalid/duplicate folds/datasets')
    if not 1<=a.max_parallel<=8 or a.min_free_mb<2000:p.error('invalid concurrency/memory guard')
    hashes={q.name:sha(q) for q in ROOT.glob('*.py')}
    if a.execute:
        report=json.loads((ROOT/'verification_report.json').read_text())
        if report.get('status')!='READY' or hashes!=report['code_sha256']:raise RuntimeError('Missing or stale full verification')
    jobs=[];runroot=ROOT/'result'/a.run_name
    for fold in a.folds:
        for ds in a.datasets:
            data=PROJECT/'五折/splits_folds'/ds/f'{ds}_fold{fold}';folder=runroot/ds/f'fold{fold}'
            command=[sys.executable,'-u',str(ROOT/'train_segdino.py'),'--data_dir',str(data),'--dataset',ds,
                     '--repo_dir',str(ASSETS/'dinov3'),'--dino_ckpt',str(ASSETS/'web_pth/dinov3_vits16_pretrain.pth'),
                     '--input_h','256','--input_w','256','--img_dir_name','img','--label_dir_name','mask',
                     '--mask_ext','.PNG' if ds=='DDTI' else '.png','--dino_size','s','--mode','unfrozen','--experiment_mode','on',
                     '--epochs','50','--batch_size','4','--lr','1e-4','--weight_decay','1e-4','--seed','42',
                     '--num_workers','4','--probe_images','8','--trace_every','1','--candidate_strength','0.05','--save_dir',str(folder/'runs')]
            job={'dataset':ds,'fold':fold,'candidate':ROOT.name,'cwd':str(ROOT),'output':str(folder),'command':command,'code_sha256':hashes}
            job['fingerprint']=hashlib.sha256(json.dumps(job,sort_keys=True).encode()).hexdigest();jobs.append(job)
    print(json.dumps({'training_jobs':len(jobs),'test_jobs':0,'max_parallel':a.max_parallel,'jobs':jobs},ensure_ascii=False,indent=2),flush=True)
    if not a.execute:return
    pending=[];finished=[]
    for job in jobs:
        folder=Path(job['output']);done=folder/'DONE.json';cp=folder/'runs/ckpts/best.pth'
        if folder.exists():
            if a.resume and done.is_file():
                d=json.loads(done.read_text())
                if d['fingerprint']==job['fingerprint'] and cp.is_file() and sha(cp)==d['checkpoint_sha256']:finished.append(d);continue
            raise FileExistsError(f'Refuse overwrite or silent restart: {folder}')
        data=Path(job['command'][job['command'].index('--data_dir')+1])/job['dataset']
        for split in ['train','val']:
            for sub in ['img','mask']:
                if not (data/split/sub).is_dir():raise FileNotFoundError(data/split/sub)
        pending.append(job)
    runroot.mkdir(parents=True,exist_ok=True);lock=runroot/'RUNNING.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    write(runroot/'plan.json',{'jobs':jobs,'test_jobs':0});active=[];failed=False
    env=dict(os.environ,MRF_MODE='mrf',MRF_DIL='1,2,3',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    try:
        while active or (pending and not failed):
            while pending and len(active)<a.max_parallel and not failed:
                free=int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=10).strip())
                if free<a.min_free_mb:break
                job=pending.pop(0);folder=Path(job['output']);folder.mkdir(parents=True)
                write(folder/'job.json',job);log=(folder/'train.log').open('x')
                process=subprocess.Popen(job['command'],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                active.append({'job':job,'process':process,'log':log,'start':time.time()})
                write(folder/'process.json',{'pid':process.pid,'start':time.time()});print('[START]',job['dataset'],job['fold'],process.pid,flush=True);time.sleep(10)
            for x in active[:]:
                rc=x['process'].poll()
                if rc is None:continue
                x['log'].close();job=x['job'];folder=Path(job['output']);cp=folder/'runs/ckpts/best.pth'
                okay=rc==0 and cp.is_file() and (folder/'runs/TRAIN_COMPLETE.json').exists()
                d={'fingerprint':job['fingerprint'],'dataset':job['dataset'],'fold':job['fold'],'returncode':rc,'elapsed_seconds':time.time()-x['start'],'test_evaluated':False}
                if okay:d['checkpoint_sha256']=sha(cp)
                else:failed=True
                write(folder/('DONE.json' if okay else 'FAILED.json'),d);finished.append(d);active.remove(x)
                print('[DONE]' if okay else '[FAILED]',job['dataset'],job['fold'],flush=True)
            write(runroot/'status.json',{'pid':os.getpid(),'updated':time.time(),'failed_stop_new_jobs':failed,
                'active':[{'dataset':x['job']['dataset'],'fold':x['job']['fold'],'pid':x['process'].pid} for x in active],
                'pending':len(pending),'finished':finished});time.sleep(5)
        if failed:raise RuntimeError('A task failed; inspect its log. No silent retry or batch change.')
        print('[ALL TRAINING COMPLETE; TEST NOT EVALUATED]',flush=True)
    finally:
        if not active:lock.unlink(missing_ok=True)


if __name__=='__main__':main()
