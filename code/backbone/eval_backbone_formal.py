#!/usr/bin/env python3
"""骨干替换正式沙盒 · best.pth 测试集评估队列。

训练阶段（run_formal4.py）只产出了 best.pth / history.json（val_dice）/ SMOKE_COMPLETE.json，
没有跑测试集。本脚本对 10 沙盒 × BUSI/TN3K × 5 折 = 100 个 best.pth 逐个执行各沙盒自带的 test.py：

    <沙盒>/results/formal/<DS>/fold<k>/test/summary.json      ← 指标
    <沙盒>/results/formal/<DS>/fold<k>/test/test_metrics.csv  ← 逐例指标

断点续跑：test/summary.json 存在且可解析 → 跳过。
失败重试 1 次（先清理残缺输出目录，因为 test.py 要求输出目录必须不存在）。

用法：
    python eval_backbone_formal.py --dry-run
    nohup python -u eval_backbone_formal.py --max-parallel 3 > logs/eval_formal.log 2>&1 &
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path('/home/zyf/Desktop/compara_model/segdino/实验补强_20261117')
SB_ROOT = PROJECT / '骨干替换正式沙盒'
SPLITS = Path('/home/zyf/Desktop/compara_model/segdino/五折/splits_folds')
PY = '/home/zyf/anaconda3/envs/segdino310/bin/python'
LOG_DIR = PROJECT / 'logs'

SANDBOXES = [d.name for d in sorted(SB_ROOT.iterdir())
             if d.is_dir() and d.name[:2].isdigit()]
DATASETS = ['BUSI', 'TN3K']
FOLDS = list(range(5))
MIN_FREE_GPU_MB = 1500


def make_jobs():
    jobs = []
    for sb in SANDBOXES:
        for ds in DATASETS:
            for fold in FOLDS:
                base = SB_ROOT / sb / 'results' / 'formal' / ds / f'fold{fold}'
                ckpt = base / 'best.pth'
                out = base / 'test'
                jobs.append({
                    'id': f'{sb}/{ds}/fold{fold}',
                    'sb': sb, 'ds': ds, 'fold': fold,
                    'ckpt': ckpt, 'out': out,
                    'cwd': str(SB_ROOT / sb),
                    'cmd': [PY, '-u', str(SB_ROOT / sb / 'test.py'),
                            '--data-root', str(SPLITS / ds / f'{ds}_fold{fold}'),
                            '--dataset', ds,
                            '--checkpoint', str(ckpt),
                            '--output', str(out)],
                    'log': LOG_DIR / f'eval_{sb}_{ds}_fold{fold}.log',
                })
    return jobs


def done(job):
    f = job['out'] / 'summary.json'
    if not f.is_file():
        return False
    try:
        s = json.loads(f.read_text())
        return s.get('n', 0) > 0
    except (OSError, ValueError):
        return False


def free_gpu_mb():
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
            text=True, timeout=10)
        return min(int(v.strip()) for v in out.strip().splitlines() if v.strip())
    except Exception:
        return 10 ** 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-parallel', type=int, default=3)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--retries', type=int, default=1)
    args = ap.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    jobs = make_jobs()
    missing = [j['id'] for j in jobs if not j['ckpt'].is_file()]
    todo = [j for j in jobs if not done(j)]
    print(f'[PLAN] 总任务={len(jobs)} 已完成={len(jobs) - len(todo)} 待评={len(todo)} '
          f'缺权重={len(missing)} 并发={args.max_parallel}', flush=True)
    if missing:
        print('[WARN] 缺少 best.pth:', missing[:10], flush=True)

    state_path = SB_ROOT / 'EVAL_STATE.json'
    state_path.write_text(json.dumps({
        'updated': time.time(), 'total': len(jobs),
        'done': [j['id'] for j in jobs if done(j)],
        'pending': [j['id'] for j in todo],
    }, ensure_ascii=False, indent=2))

    if args.dry_run:
        for j in todo[:10]:
            print('  ', j['id'], '->', j['out'], flush=True)
        return

    log = (LOG_DIR / 'eval_formal_queue.log').open('a')

    def say(msg):
        line = f'[{time.strftime("%F %T")}] {msg}'
        print(line, flush=True)
        log.write(line + '\n')
        log.flush()

    say(f'[START] 待评 {len(todo)} 个，并发 {args.max_parallel}')
    active = []
    finished = []
    attempts = {}

    while todo or active:
        while todo and len(active) < args.max_parallel:
            if free_gpu_mb() < MIN_FREE_GPU_MB:
                if not active:
                    time.sleep(30)
                    continue
                break
            j = todo.pop(0)
            if j['out'].exists():
                shutil.rmtree(j['out'], ignore_errors=True)   # test.py 要求输出目录不存在
            if j['log'].exists():
                j['log'].unlink()
            f = j['log'].open('w')
            p = subprocess.Popen(j['cmd'], cwd=j['cwd'], stdin=subprocess.DEVNULL,
                                 stdout=f, stderr=subprocess.STDOUT)
            active.append({'job': j, 'proc': p, 'log': f, 't0': time.time()})
            say(f"[EVAL START] {j['id']} pid={p.pid} 剩余={len(todo)}")
            time.sleep(3)

        for a in active[:]:
            rc = a['proc'].poll()
            if rc is None:
                continue
            j = a['job']
            a['log'].close()
            active.remove(a)
            if rc == 0 and done(j):
                say(f"[EVAL DONE] {j['id']} 用时{int(time.time() - a['t0'])}s")
                finished.append({'id': j['id'], 'ok': True})
            else:
                n = attempts.get(j['id'], 0) + 1
                attempts[j['id']] = n
                if n <= args.retries:
                    say(f"[RETRY] {j['id']} rc={rc}，第 {n} 次重试")
                    todo.insert(0, j)
                else:
                    say(f"[FAILED] {j['id']} rc={rc} 日志={j['log']}")
                    finished.append({'id': j['id'], 'ok': False, 'rc': rc})

        state_path.write_text(json.dumps({
            'updated': time.time(), 'total': len(jobs),
            'done': [f['id'] for f in finished if f['ok']] +
                    [j['id'] for j in jobs if done(j)],
            'pending': [j['id'] for j in todo],
            'active': [a['job']['id'] for a in active],
            'failed': [f for f in finished if not f['ok']],
        }, ensure_ascii=False, indent=2))
        if todo or active:
            time.sleep(5)

    nfail = sum(1 for f in finished if not f['ok'])
    say(f'[ALL COMPLETE] 完成 {len(finished) - nfail}，失败 {nfail}')
    if nfail:
        sys.exit(1)


if __name__ == '__main__':
    main()
