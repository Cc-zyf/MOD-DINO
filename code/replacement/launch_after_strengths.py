"""Wait for existing K0/K10 queue, verify results, then exec 6-worker replacements."""
from pathlib import Path
import fcntl
import hashlib
import importlib.util
import json
import os
import time
ROOT=Path(__file__).resolve().parent
SOURCE=Path('/home/zyf/Desktop/compara_model/segdino/五折/模块内部消融/新消融沙盒')

def main():
    lock=(ROOT/'followup_driver.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('Follow-up driver already running')
    audit=json.loads((ROOT/'final_review.json').read_text())
    assert audit['passed'],'Delivery review not passed'
    for rel,digest in audit['approved_code_sha256'].items():
        if hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()!=digest:
            raise SystemExit('Code changed after review: '+rel)
    spec=importlib.util.spec_from_file_location('queue_validation',ROOT/'run_queue.py')
    q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
    while True:
        busy=[]
        locks=[]
        for name in ('K0','K10'):
            f=(SOURCE/name/'queue_status.lock').open('a')
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:busy.append(name)
            locks.append(f)
        if busy:
            for f in locks:f.close()
            print(time.strftime('%F %T'),'WAIT previous queues:',','.join(busy),flush=True)
            time.sleep(30);continue
        # Once no predecessor queue is active, validate every finished fold.
        for name,expected in [('K0','K0_strength0'),('K10','K10_strength010')]:
            namespace={};exec((SOURCE/name/'candidate_config.py').read_text(),namespace)
            expected=namespace['CANDIDATE_ID']
            for ds in ('BUSI','DDTI','UDIAT','TN3K'):
                for i in range(5):
                    out=SOURCE/name/'result'/ds/('fold%d'%i)
                    if not q.complete(out,expected):
                        raise SystemExit('Predecessor incomplete or invalid; not launching: '+str(out))
            status=json.loads((SOURCE/name/'queue_status.json').read_text())
            if status.get('active') or status.get('pending') or status.get('failed'):
                raise SystemExit('Predecessor status not clean: '+name)
        # Check GPU workers left by a killed predecessor scheduler, too.
        orphans=[]
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():continue
            try:cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
            except (OSError,ProcessLookupError):continue
            if any(str(SOURCE/name/'train_fast.py') in cmd or str(SOURCE/name/'test_fast.py') in cmd
                   for name in ('K0','K10')):orphans.append(proc.name)
        if orphans:raise SystemExit('Previous workers still alive: '+','.join(orphans))
        # Hold predecessor locks through exec; one waiting driver only.
        for f in locks:os.set_inheritable(f.fileno(),True)
        os.set_inheritable(lock.fileno(),True)
        print(time.strftime('%F %T'),'PREDECESSORS COMPLETE; START 6-channel replacement queue',flush=True)
        os.execvp('python3',['python3','-u',str(ROOT/'run_queue.py'),'--channels','6'])

if __name__=='__main__':main()

