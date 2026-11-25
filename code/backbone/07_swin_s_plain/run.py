import argparse,json,subprocess,sys
from pathlib import Path
from variant import CONFIG
R=Path(__file__).parent;P=Path('/home/zyf/Desktop/compara_model/segdino');PY='/home/zyf/anaconda3/envs/segdino310/bin/python'
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['dry','smoke','formal'],default='dry');p.add_argument('--dataset',choices=['BUSI','TN3K'],default='BUSI');p.add_argument('--fold',type=int,default=0);a=p.parse_args()
if a.mode=='formal' and not (R/'FORMAL_UNLOCKED').exists():raise RuntimeError('Formal training locked until user accepts smoke report')
ep=1 if a.mode!='formal' else 50;data=P/'五折/splits_folds'/a.dataset/f'{a.dataset}_fold{a.fold}';out=R/'results'/a.mode/a.dataset/f'fold{a.fold}'
cmd=[PY,'-u',str(R/'train.py'),'--backbone',CONFIG['backbone'],'--enhanced',str(int(CONFIG['enhanced'])),'--pretrained',CONFIG['pretrained'],'--data-root',str(data),'--dataset',a.dataset,'--fold',str(a.fold),'--output',str(out),'--epochs',str(ep)]
print(json.dumps({'command':cmd,'formal_locked':not (R/'FORMAL_UNLOCKED').exists()},indent=2));
if a.mode!='dry':subprocess.run(cmd,check=True,cwd=R)
