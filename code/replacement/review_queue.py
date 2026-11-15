"""Scheduling validation using temporary dummy files, never real training."""
from pathlib import Path
import csv
import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
ROOT=Path('/home/zyf/Desktop/compara_model/segdino/五折/模块替换消融/六替换沙盒')

def main():
    spec=importlib.util.spec_from_file_location('tested_queue',ROOT/'run_queue.py')
    q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
    with tempfile.TemporaryDirectory(prefix='queue_review_',dir=str(ROOT)) as temp:
        tmp=Path(temp);q.PROJECT=tmp/'project'
        out=tmp/'results/BUSI/fold0';runs=out/'runs';runs.mkdir(parents=True)
        ck=runs/'ckpts/best.pth';ck.parent.mkdir();ck.write_bytes(b'test fixture only, not a real checkpoint')
        cfg={'variant':'K0_strength0','dataset':'BUSI','data_root':str(q.PROJECT/'五折/splits_folds/BUSI/BUSI_fold0'),
             'mode':'unfrozen','experiment_mode':'on','input_size':[256,256],'dino_size':'s',
             'mrf':{'mode':'mrf','dilations':[1,2,3]},'mask_ext':'.png','candidate':{'strength':0.0}}
        for split in ('train','val','test'):
            data=Path(cfg['data_root'])/'BUSI'/split
            for folder in ('img','mask'):
                (data/folder).mkdir(parents=True);(data/folder/'sample.png').write_bytes(b'fixture')
        c=runs/'experiment_config.json';c.write_text(json.dumps(cfg))
        (runs/'TRAIN_COMPLETE.json').write_text('{"epochs":50}')
        res=out/'results/eval';res.mkdir(parents=True)
        row={'id':'sample','dice':.8,'iou':.7}
        with (res/'test_metrics.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
        summary={'variant':'K0_strength0','dataset':'BUSI','mode':'on','n':1,'dice':.8,'iou':.7,
                 'checkpoint_sha256':q.sha(ck)}
        (res/'summary.json').write_text(json.dumps(summary))
        assert q.complete(out,'K0_strength0')
        cfg['data_root']+='wrong';c.write_text(json.dumps(cfg))
        assert not q.complete(out,'K0_strength0')
        cfg['data_root']=cfg['data_root'][:-5];c.write_text(json.dumps(cfg))
        summary['checkpoint_sha256']='wrong';(res/'summary.json').write_text(json.dumps(summary))
        assert not q.complete(out,'K0_strength0')
        summary['checkpoint_sha256']=q.sha(ck);(res/'summary.json').write_text(json.dumps(summary))
        with (res/'test_metrics.csv').open('a') as f:f.write('sample,0.8,0.7\n')
        assert not q.complete(out,'K0_strength0')
        q.preflight_data(Path(cfg['data_root']),'BUSI')
        (Path(cfg['data_root'])/'BUSI/train/mask/sample.png').unlink()
        q._DATA_PREFLIGHT_CACHE.clear()
        try:q.preflight_data(Path(cfg['data_root']),'BUSI')
        except FileNotFoundError:pass
        else:raise AssertionError('missing mask accepted')
        # A worker inherits the queue lock: killing/exiting the parent cannot
        # make a second scheduler overlap its still-running child.
        lock=tmp/'lock';f=lock.open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        child=subprocess.Popen([sys.executable,'-c',"import time;print('READY',flush=True);time.sleep(.5)"],
            stdout=subprocess.PIPE,pass_fds=(f.fileno(),),universal_newlines=True)
        assert child.stdout.readline().strip()=='READY';f.close()
        f2=lock.open('a')
        try:fcntl.flock(f2,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise AssertionError('orphan child lost lock')
        child.wait();fcntl.flock(f2,fcntl.LOCK_EX|fcntl.LOCK_NB);f2.close()
    checks=[['--reuse-only','--sandboxes','R1_MRF_ASPP'],
            ['--dry-run','--sandboxes','R1_MRF_ASPP','--folds','0','0']]
    for args in checks:
        p=subprocess.run([sys.executable,str(ROOT/'run_queue.py'),*args],capture_output=True)
        assert p.returncode==2,'invalid CLI was not rejected'
    p=subprocess.run([sys.executable,str(ROOT/'run_queue.py'),'--dry-run'],capture_output=True,text=True)
    assert p.returncode==0,p.stdout+p.stderr
    plan=json.loads(p.stdout)
    assert len(plan['pending'])==80 and len(plan['reused'])==40 and not plan['blocked']
    assert len({j['id'] for j in plan['pending']})==80
    for j in plan['pending']:
        assert j['train'][j['train'].index('--epochs')+1]=='50'
        assert j['train'][j['train'].index('--batch_size')+1]=='4'
        assert j['train'][j['train'].index('--candidate_strength')+1]=='0.05'
    report={'passed':True,'new_training_jobs':80,'reuse_jobs':40,'blocked_jobs':0,
        'wrong_fold_rejected':True,'wrong_checkpoint_hash_rejected':True,
        'duplicate_test_ids_rejected':True,'missing_mask_rejected':True,
        'duplicate_cli_rejected':True,'reuse_only_cannot_start_new_training':True,
        'worker_inherited_lock_verified':True,'actual_training_launched':False}
    (ROOT/'queue_review.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
if __name__=='__main__':main()

