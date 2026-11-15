"""CPU-only interface/backprop audit; no dataset training and no GPU contention."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path('/home/zyf/Desktop/compara_model/segdino/五折/模块替换消融/六替换沙盒')
PY='/home/zyf/anaconda3/envs/segdino310/bin/python'

def one(name):
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(42)
    os.environ['MRF_MODE']='mrf';os.environ['MRF_DIL']='1,2,3'
    sys.path.insert(0,str(ROOT/name))
    import engine as E
    spec=json.loads((ROOT/'experiments.json').read_text())[name]
    args=E.parser(True).parse_args([
        '--data_dir','/home/zyf/Desktop/compara_model/segdino/五折/splits_folds/BUSI/BUSI_fold0',
        '--dataset','BUSI','--repo_dir','/home/zyf/Desktop/code/model_compare/segdino-main/dinov3',
        '--dino_ckpt','/home/zyf/Desktop/code/model_compare/segdino-main/web_pth/dinov3_vits16_pretrain.pth',
        '--input_h','64','--input_w','96','--candidate_strength',spec['strength'],'--save_dir','unused'])
    model=E.build_model(args).cpu()
    # PyTorch removes aliases in parameters(); check the unfiltered names too.
    params=list(model.named_parameters(remove_duplicate=False))
    assert len(params)==len({id(p) for _,p in params}),'duplicate parameter registration'
    assert E.config(args)['variant']==spec['expected_id']
    seen={}
    hooks=[]
    for i in range(1,5):
        hooks.append(getattr(model.head.scratch,'layer%d_rn'%i).register_forward_hook(
            lambda m,x,y,i=i:seen.update({'alignment%d'%i:list(y.shape)})))
    hooks.append(model.backbone.patch_embed.proj.register_forward_hook(
        lambda m,x,y:seen.update({'tokens':list(y.shape)})))
    opt=torch.optim.SGD(model.parameters(),lr=.001)
    model.train()
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        out=model(torch.randn(1,3,64,96))
        assert out.shape==(1,1,64,96) and torch.isfinite(out).all()
        loss=torch.nn.functional.binary_cross_entropy_with_logits(out,torch.rand_like(out))
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        opt.step()
    assert seen['tokens']==[1,384,8,12]
    assert all(seen['alignment%d'%i]==[1,128,8,12] for i in range(1,5))
    # Check the changed module's internal weights receive gradients (including
    # the second step for zero-initialized residual projections).
    kind=spec['kind']
    if kind in ('aspp','rfb'):target=model.head.scratch.layer1_rn
    elif kind in ('stem','static'):target=model.backbone.patch_embed.proj
    elif kind=='cbam':target=model.replacement_cbam
    else:target=model.deform_dw_conv
    assert any(p.grad is not None and p.grad.abs().max()>0 for p in target.parameters())
    model.load_state_dict(model.state_dict(),strict=True)
    for h in hooks:h.remove()
    # A separate 256x256 build checks the actual production token grid.
    del model,opt,target
    args.input_h=256;args.input_w=256
    model=E.build_model(args).cpu().eval()
    with torch.no_grad():
        tokens=model.backbone.patch_embed.proj(torch.randn(1,3,256,256))
        assert tokens.shape==(1,384,32,32)
        pred=model(torch.randn(1,3,256,256))
        assert pred.shape==(1,1,256,256) and torch.isfinite(pred).all()
    result={'sandbox':name,'passed':True,'device':'cpu','production_shape':[1,1,256,256],
        'production_token_shape':list(tokens.shape),'non_square_shape':[1,1,64,96],
        'two_backward_steps_finite':True,'replacement_gradient_nonzero':True,
        'duplicate_parameters':False,'parameter_count':sum(p.numel() for p in model.parameters()),
        'formal_lga_coordinates':'unchanged; CBAM/DWConv replace sampling completely',
        'training_launched':False}
    (ROOT/name/'verification_report.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--one');a=ap.parse_args()
    if a.one:return one(a.one)
    reports=[]
    for name in json.loads((ROOT/'experiments.json').read_text()):
        p=subprocess.run([PY,__file__,'--one',name],capture_output=True,text=True)
        if p.returncode:
            print(p.stdout);print(p.stderr);raise SystemExit(p.returncode)
        reports.append(json.loads((ROOT/name/'verification_report.json').read_text()))
        print(name,'PASS',reports[-1]['parameter_count'],flush=True)
    (ROOT/'verification_report.json').write_text(json.dumps(reports,indent=2))
if __name__=='__main__':main()

