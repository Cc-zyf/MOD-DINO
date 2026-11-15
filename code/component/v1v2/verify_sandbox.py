"""Numerical, real-BCE gradient, logging and checkpoint checks. No production training."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
from combination import enforce_settings, ENABLE_MRF, ENABLE_LGA, COMBINATION
enforce_settings()
import torch
from torch import nn
from torch.nn import functional as F
from candidate_projection import CandidateProjection
from candidate_config import KIND, DEFAULT_STRENGTH, EXPECTED_ADDED_PARAMETERS


def unit():
    torch.set_num_threads(1);torch.manual_seed(911)
    old=nn.Conv2d(3,384,16,8,4);p=CandidateProjection(old).eval()
    shape_results=[]
    for h,w in [(64,96),(96,64),(256,256)]:
        x=torch.randn(1,3,h,w)
        with torch.no_grad():
            y=p(x);base=old(x)
        assert torch.equal(y,base),(h,w,float((y-base).abs().max()))
        shape_results.append({'hw':[h,w],'initial_absmax':float((y-base).abs().max())})
    p.train();opt=torch.optim.AdamW(p.parameters(),lr=.003)
    grads=[];x=torch.randn(2,3,64,96);target=torch.randn(2,384,8,12)
    for step in range(5):
        opt.zero_grad();y=p(x);loss=(y-target).square().mean();loss.backward()
        grads.append({n:float(v.grad.norm()) if v.grad is not None else None for n,v in p.named_parameters()})
        opt.step()
    extras=[n for n,_ in p.named_parameters() if n not in ['weight','bias']]
    assert sum(v.numel() for n,v in p.named_parameters() if n in extras)==EXPECTED_ADDED_PARAMETERS
    assert all(any(row[n] is not None and row[n]>0 for row in grads) for n in extras),'unit gradient dead path'
    p.eval();p.reset_diagnostics();p(x);metrics=p.diagnostics(stop=True)
    if KIND=='geometry':
        assert metrics['dx_absmax']<=DEFAULT_STRENGTH+1e-6 and metrics['sx_delta_absmax']<=.100001
        # Coordinate convention check: a point kernel on affine ramps has exact predictable shift/scale.
        ramp=torch.arange(96).view(1,1,1,96).expand(1,3,64,96).float()
        with torch.no_grad():
            p.weight.zero_();p.weight[:,0,7,7]=1;p.bias.zero_()
            geo=torch.zeros(1,4,8,12);geo[:,0]=.5
            v,_=p._sample(ramp,geo,8,12);ref,_=p._sample(ramp,torch.zeros_like(geo),8,12)
            assert torch.allclose((v-ref)[:,:,1:-1,1:-1],torch.full_like(v[:,:,1:-1,1:-1],.5),atol=2e-5)
            geo.zero_();geo[:,2]=.1
            v,_=p._sample(ramp,geo,8,12)
            assert torch.allclose((v-ref)[:,:,1:-1,1:-1],torch.full_like(v[:,:,1:-1,1:-1],-.05),atol=2e-5)
    else:
        assert metrics['coefficient_absmax']<=DEFAULT_STRENGTH+1e-6
        assert metrics['coefficient_sum_error']<1e-7 and metrics['quadrant_reconstruction_error']<1e-4
        assert metrics['conditioner_global_gain_min']>=.899999 and metrics['conditioner_global_gain_max']<=1.100001
        assert p.conditioner.output.bias is None
        assert not p.conditioner.output_norm.affine
    for mode in ['base']+p.probe_modes:
        p.set_mode(mode)
        with torch.no_grad():assert p(x).shape==(2,384,8,12)
    return {'shape_checks':shape_results,'gradient_steps':grads,'added_parameters':EXPECTED_ADDED_PARAMETERS,
            'learned_diagnostics':metrics}


def full(args):
    import engine as E,reference_engine as R
    from diagnostics import Recorder,paired_probe
    from runtime_driver import fingerprint,evaluate
    device=torch.device('cuda');report={}
    common=dict(data_dir=str(Path(args.project)/'五折/splits_folds/BUSI/BUSI_fold0'),dataset='BUSI',
                input_h=256,input_w=256,dino_size='s',repo_dir=args.repo,dino_ckpt=args.pretrained,
                img_dir_name='img',label_dir_name='mask',mask_ext='.png',mode='unfrozen',experiment_mode='on',
                num_workers=0,batch_size=2,candidate_strength=DEFAULT_STRENGTH,probe_images=2,trace_every=1,
                seed=42,epochs=1,lr=1e-4,weight_decay=1e-4)
    a=argparse.Namespace(**common);shapes=[]
    for h,w in [(128,192),(192,128),(256,256)]:
        a.input_h=h;a.input_w=w
        torch.manual_seed(42);base=R.build_model(a).to(device).eval()
        torch.manual_seed(42);model=E.build_model(a).to(device).eval()
        ours=model.state_dict();state=base.state_dict()
        from blocks import MRFBlock
        assert sum(isinstance(m,MRFBlock) for m in model.modules())==(4 if ENABLE_MRF else 0)
        assert hasattr(model,'deform_offset_conv')==ENABLE_LGA
        assert hasattr(model,'deform_zero_proj')==ENABLE_LGA
        assert model.backbone.patch_embed.proj.stride==(8,8)
        assert all(torch.equal(v,ours[k]) for k,v in state.items()),'base initialization changed'
        extra=set(ours)-set(state)
        assert extra and all(k.startswith('backbone.patch_embed.proj.') for k in extra)
        params=list(model.named_parameters(remove_duplicate=False))
        assert len({id(v) for n,v in params})==len(params),'duplicate Parameter registration'
        x=torch.randn(1,3,h,w,device=device)
        with torch.no_grad():
            y=base(x);z=model(x)
        assert torch.equal(y,z),(h,w,float((y-z).abs().max()))
        shapes.append({'hw':[h,w],'max_logit_absdiff':float((y-z).abs().max())})
        del base,model
    a.input_h=a.input_w=256
    torch.manual_seed(42);model=E.build_model(a).to(device)
    loader=E.make_loader(a,'train',False);batch=next(iter(loader));image,target,meta,hr=E.unpack(batch,device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    grads=[];projection=model.backbone.patch_embed.proj
    added=[n for n,v in projection.named_parameters() if n not in ('weight','bias')]
    start=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory() as temporary:
        rec=Recorder(model,Path(temporary)/'diagnostics')
        # Recorders must not change output, RNG, or gradients' numerical path.
        model.eval()
        with torch.no_grad():plain=model(image)
        rec.begin(0,'logging_equivalence',0,list(meta['id']),target)
        with torch.no_grad():observed=model(image)
        rec.finish()
        assert torch.equal(plain,observed),'recorder changes same-mode logits'
        model.train()
        for step in range(5):
            optimizer.zero_grad();projection.reset_diagnostics();rec.begin(1,'train',step,list(meta['id']),target)
            output=model(image)
            loss=F.binary_cross_entropy_with_logits(output,target)+model.auxiliary_loss(target)
            assert torch.isfinite(loss);loss.backward()
            g={n:float(v.grad.norm()) if v.grad is not None else None for n,v in projection.named_parameters()}
            grads.append(g);rec.parameter_gradients(1,step);rec.finish();optimizer.step()
        assert all(any(row[n] is not None and row[n]>0 for row in grads) for n in added),'real BCE dead gradient path'
        model.eval();before=fingerprint(model)
        val=E.make_loader(a,'val',False).dataset
        rows=paired_probe(model,val,rec,1,device,n=2)
        assert before==fingerprint(model),'probe mutates state'
        assert all('dice_'+m in r for r in rows for m in projection.probe_modes)
        checkpoint=Path(temporary)/'best.pth';E.save_ckpt(checkpoint,model,a,1,.5,.4)
        E.load_checked(model,checkpoint,E.config(a),device)
        bad=E.config(a);bad['candidate']=dict(bad['candidate'],strength=DEFAULT_STRENGTH+.001)
        rejected=False
        try:E.load_checked(model,checkpoint,bad,device)
        except RuntimeError:rejected=True
        assert rejected,'mismatched strength checkpoint accepted'
        bad=E.config(a);bad['combination']='another_combination'
        rejected=False
        try:E.load_checked(model,checkpoint,bad,device)
        except RuntimeError:rejected=True
        assert rejected,'wrong combination checkpoint accepted'
        with gzip.open(Path(temporary)/'diagnostics/activation_trace.jsonl.gz','rt') as f:trace=f.read()
        assert 'functional.patch_projection.' in trace and 'attention_compute' in trace
        assert (Path(temporary)/'diagnostics/backward_trace.jsonl.gz').stat().st_size>0
        report.update(full_model_shapes=shapes,real_bce_gradients=grads,paired_probe=rows,
                      wrong_checkpoint_rejected=True,peak_allocated_mb=torch.cuda.max_memory_allocated()/1024**2,
                      added_trainable_parameters=sum(v.numel() for n,v in projection.named_parameters() if n in added),
                      logging_output_identical=True)
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--pretrained',required=True)
    p.add_argument('--project',default='/home/zyf/Desktop/compara_model/segdino');a=p.parse_args()
    root=Path(__file__).resolve().parent
    report={'combination':COMBINATION,'module_switches':enforce_settings(),'unit':unit(),'full':full(a)}
    report.update(status='READY',code_sha256={q.name:hashlib.sha256(q.read_bytes()).hexdigest() for q in root.glob('*.py')})
    (root/'verification_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'status':'READY','kind':KIND,'added_parameters':EXPECTED_ADDED_PARAMETERS},indent=2))


if __name__=='__main__':main()
