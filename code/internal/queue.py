"""Fixed 6-channel queue for internal-ablation sandboxes.

Runs train+test for every (sandbox x dataset x fold). Each fold is train->test
chained. Exactly MAX_PARALLEL slots kept busy at all times; a finished job is
replaced immediately. Diagnostics off via train_fast.py/test_fast.py.

Resume: re-running this script skips finished stages via train_done/test_done
(marks TRAIN_COMPLETE.json / results/*/summary.json). Half-finished runs dirs are
cleaned and re-trained.

Usage:
    python queue.py --dry-run
    python queue.py [--sandboxes M1 M2 D1 D2]
    nohup python queue.py --sandboxes M1 M2 D1 D2 > queue.log 2>&1 &
"""
import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = Path('/home/zyf/Desktop/compara_model/segdino')
ASSETS = Path('/home/zyf/Desktop/code/model_compare/segdino-main')
PY = '/home/zyf/anaconda3/envs/segdino310/bin/python'

DATASETS = ['BUSI', 'DDTI', 'UDIAT', 'TN3K']
FOLDS = list(range(5))
EXT = {'DDTI': '.PNG', 'TN3K': '.jpg'}
MAX_PARALLEL = 6  # fixed, never lowered

# 每个沙盒的 MRF 环境变量（消融点由沙盒代码锁定，这里显式给定以自检）
SB_MRF = {
    'K0': ('mrf', '1,2,3'),
    'K10': ('mrf', '1,2,3'),
    'C1': ('mrf', '1,2,3'),   # ② 去全局增益，①③ 完整
    'C2': ('mrf', '1,2,3'),   # ② 去 descriptor，①③ 完整
    'C3': ('mrf', '1,2,3'),   # ② 去局部残差，①③ 完整
    'M1': ('gn', '1,2,3'),    # ① MRF→Conv+GN+GELU，②③ 完整
    'M2': ('mrf', '1,1,1'),   # ① MRF dilation 1,1,1，②③ 完整
    'D1': ('mrf', '1,2,3'),   # ③ deform→固定四点，①② 完整
    'D2': ('mrf', '1,2,3'),   # ③ deform→DWConv，①② 完整
}


def make_jobs(sandboxes, datasets=DATASETS):
    jobs = []
    for sb in sandboxes:
        sb_root = ROOT / sb
        mrf_mode, mrf_dil = SB_MRF[sb]
        for ds in datasets:
            for fold in FOLDS:
                data = PROJECT / '五折/splits_folds' / ds / f'{ds}_fold{fold}'
                out = sb_root / 'result' / ds / f'fold{fold}'
                common = ['--data_dir', str(data), '--dataset', ds,
                          '--repo_dir', str(ASSETS / 'dinov3'),
                          '--dino_ckpt', str(ASSETS / 'web_pth/dinov3_vits16_pretrain.pth'),
                          '--input_h', '256', '--input_w', '256',
                          '--img_dir_name', 'img', '--label_dir_name', 'mask',
                          '--mask_ext', EXT.get(ds, '.png'), '--dino_size', 's',
                          '--mode', 'unfrozen', '--experiment_mode', 'on',
                          '--candidate_strength', {'K0': '0', 'K10': '0.10'}.get(sb, '0.05')]
                train_cmd = [PY, '-u', str(sb_root / 'train_fast.py'), *common,
                             '--epochs', '50', '--batch_size', '4', '--lr', '1e-4',
                             '--weight_decay', '1e-4', '--seed', '42', '--num_workers', '4',
                             '--probe_images', '8', '--trace_every', '1',
                             '--save_dir', str(out / 'runs')]
                test_cmd = [PY, '-u', str(sb_root / 'test_fast.py'), *common,
                            '--num_workers', '4', '--batch_size', '1', '--candidate_eval_mode', 'on',
                            '--ckpt', str(out / 'runs/ckpts/best.pth'),
                            '--save_root', str(out / 'results')]
                env = dict(os.environ, MRF_MODE=mrf_mode, MRF_DIL=mrf_dil,
                           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                           OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1')
                jobs.append({'id': f'{sb}/{ds}/fold{fold}', 'sb': sb, 'ds': ds, 'fold': fold,
                             'cwd': str(sb_root), 'out': out,
                             'train_cmd': train_cmd, 'test_cmd': test_cmd, 'env': env})
    return jobs


def train_done(job):
    marker = job['out'] / 'runs/TRAIN_COMPLETE.json'
    best = job['out'] / 'runs/ckpts/best.pth'
    return marker.exists() and best.is_file() and best.stat().st_size > 0


def test_done(job):
    results = job['out'] / 'results'
    if not results.exists():
        return False
    summaries = list(results.glob('*/summary.json'))
    return len(summaries) > 0


def run_stage(job, stage, log_path):
    cmd = job['train_cmd'] if stage == 'train' else job['test_cmd']
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, 'w') as log:
        proc = subprocess.Popen(cmd, cwd=job['cwd'], env=job['env'],
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        return proc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--sandboxes', nargs='+', default=['M1', 'M2', 'D1', 'D2'],
                    choices=list(SB_MRF.keys()),
                    help='sandboxes to dispatch (default: M1 M2 D1 D2)')
    ap.add_argument('--datasets', nargs='+', choices=DATASETS, default=None)
    args = ap.parse_args()
    strength_runs = set(args.sandboxes) & {'K0', 'K10'}
    if strength_runs and len(args.sandboxes) != 1:
        ap.error('Run K0 or K10 in its own queue')
    status_path = ROOT / args.sandboxes[0] / 'queue_status.json' if strength_runs else ROOT / 'queue_status.json'

    if strength_runs and not args.dry_run:
        import fcntl
        queue_lock = status_path.with_suffix('.lock').open('a')
        try:
            fcntl.flock(queue_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            ap.error('A queue for this strength is already running')

    if args.sandboxes == ['K10'] and not args.dry_run:
        try:
            k0_status = json.loads((ROOT / 'K0/queue_status.json').read_text())
            k0_jobs = make_jobs(['K0'], ['BUSI', 'TN3K'])
            ready = (not any(k0_status[key] for key in ('active', 'pending', 'failed'))
                     and all(train_done(j) and test_done(j) for j in k0_jobs))
        except (OSError, ValueError, KeyError):
            ready = False
        if not ready:
            ap.error('K10 requires all 10 K0 train and test results')

    jobs = make_jobs(args.sandboxes, args.datasets or (["BUSI", "TN3K"] if strength_runs else DATASETS))
    # Build per-fold unit: train then test. A fold needs training if not done,
    # else testing if not done, else nothing. (resume: skips completed stages)
    todo = []  # list of (job, stage)
    for j in jobs:
        if not train_done(j):
            # Clear any half-finished runs dir (no TRAIN_COMPLETE marker) to avoid
            # appending epochs onto a stale summary or mixing old checkpoints.
            runs = j['out'] / 'runs'
            if not args.dry_run and runs.exists() and not (runs / 'TRAIN_COMPLETE.json').exists():
                if strength_runs:
                    raise SystemExit(f'Partial strength run requires review: {runs}')
                print(f'[CLEAN] removing half-finished runs for {j["id"]}', flush=True)
                shutil.rmtree(runs, ignore_errors=True)
            todo.append((j, 'train'))
        elif not test_done(j):
            todo.append((j, 'test'))

    print(f'[QUEUE] total jobs={len(jobs)}  pending stages={len(todo)}  max_parallel={MAX_PARALLEL}', flush=True)
    for j, stage in todo:
        print(f'  pending: {j["id"]} ({stage})', flush=True)
    if args.dry_run:
        return

    active = []  # list of dict(job, stage, proc, log)
    done_count = 0
    failed = []

    def launch(job, stage):
        stage_log = job['out'] / f'logs/{stage}.log'
        proc = run_stage(job, stage, stage_log)
        active.append({'job': job, 'stage': stage, 'proc': proc, 'log': stage_log})
        print(f'[START {stage}] {job["id"]} pid={proc.pid}  active={len(active)}', flush=True)

    try:
        while todo or active:
            # Reap finished processes.
            for a in active[:]:
                rc = a['proc'].poll()
                if rc is None:
                    continue
                j, stage = a['job'], a['stage']
                active.remove(a)
                if rc != 0:
                    failed.append({'id': j['id'], 'stage': stage, 'rc': rc, 'log': str(a['log'])})
                    print(f'[FAILED {stage}] {j["id"]} rc={rc} log={a["log"]}', flush=True)
                else:
                    print(f'[DONE {stage}] {j["id"]}', flush=True)
                    if stage == 'train':
                        if train_done(j):
                            # chain the test stage at the FRONT so it runs right away
                            # (in parallel with remaining trainings), not after them.
                            todo.insert(0, (j, 'test'))
                        else:
                            failed.append({'id': j['id'], 'stage': 'train', 'rc': 'no-marker'})
                    else:
                        done_count += 1
            # Refill slots up to MAX_PARALLEL.
            while todo and len(active) < MAX_PARALLEL:
                j, stage = todo.pop(0)
                launch(j, stage)
            # Persist status.
            status = {'updated': time.time(), 'active': [{'id': a['job']['id'], 'stage': a['stage']} for a in active],
                      'pending': len(todo), 'done_tests': done_count, 'failed': failed}
            status_path.write_text(json.dumps(status, indent=2))
            time.sleep(5)
    except KeyboardInterrupt:
        print('[INTERRUPT] leaving running processes; re-run to adopt/resume', flush=True)
        return

    print(f'[ALL DONE] tests completed={done_count} failed={len(failed)}', flush=True)
    if failed:
        print('FAILED:', json.dumps(failed, indent=2), flush=True)


if __name__ == '__main__':
    main()
