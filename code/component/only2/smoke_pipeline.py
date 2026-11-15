"""Real-image tiny end-to-end smoke. Test endpoint uses val images, never official test."""
from pathlib import Path
import argparse,json,os,sys

import torch
from torch.utils.data import DataLoader


def main():
    p=argparse.ArgumentParser();p.add_argument('--candidate',required=True);p.add_argument('--dataset',choices=['BUSI','DDTI'],required=True)
    a=p.parse_args();root=Path(a.candidate).resolve();sys.path.insert(0,str(root))
    from combination import enforce_settings
    enforce_settings()
    import engine as E
    from candidate_config import DEFAULT_STRENGTH
    output=root/'result/_verification'/('smoke_'+a.dataset)
    output.mkdir(parents=True,exist_ok=False)
    original_loader=E.make_loader
    def tiny(args,split,needs_highres):
        real_split='val' if split=='test' else split
        source=original_loader(args,real_split,needs_highres).dataset
        source.pairs=source.pairs[:8 if split=='train' else 4]
        return DataLoader(source,batch_size=4 if split=='train' else 1,shuffle=split=='train',drop_last=split=='train',num_workers=0)
    E.make_loader=tiny
    project=Path('/home/zyf/Desktop/compara_model/segdino');assets=Path('/home/zyf/Desktop/code/model_compare/segdino-main')
    common=['--data_dir',str(project/'五折/splits_folds'/a.dataset/(a.dataset+'_fold0')),'--dataset',a.dataset,
            '--repo_dir',str(assets/'dinov3'),'--dino_ckpt',str(assets/'web_pth/dinov3_vits16_pretrain.pth'),
            '--mask_ext','.PNG' if a.dataset=='DDTI' else '.png','--num_workers','0','--probe_images','2','--trace_every','1']
    sys.argv=['smoke-train',*common,'--epochs','1','--save_dir',str(output/'runs')]
    E.main_train()
    cp=output/'runs/ckpts/best.pth'
    assert cp.is_file() and (output/'runs/TRAIN_COMPLETE.json').exists()
    sys.argv=['smoke-test-validation-images',*common,'--batch_size','1','--ckpt',str(cp),'--save_root',str(output/'test_endpoint_validation_images')]
    E.main_test()
    summary=next((output/'test_endpoint_validation_images').rglob('summary.json'))
    obj=json.loads(summary.read_text());assert obj['n']==4 and obj['state_unchanged']
    ep=json.loads((output/'runs/epoch_summary.jsonl').read_text())
    assert ep['n']==4
    (output/'SMOKE_PASSED.json').write_text(json.dumps({'passed':True,'dataset':a.dataset,'train_images':8,'validation_images':4,
        'epochs':1,'test_endpoint_source':'four validation images, not official test','production_training':False},indent=2))
    print('SMOKE PASSED',root.name,a.dataset,flush=True)


if __name__=='__main__':main()
