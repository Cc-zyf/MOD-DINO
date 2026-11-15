"""Sampled activation traces and fixed-validation paired probes; no optimizer changes."""
import csv
import gzip
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def first_tensor(value):
    if torch.is_tensor(value):return value
    if isinstance(value,(list,tuple)):
        for x in value:
            result=first_tensor(x)
            if result is not None:return result
    return None


class Recorder:
    def __init__(self,model,path):
        self.model=model;self.path=Path(path);self.path.mkdir(parents=True,exist_ok=True)
        self.active=False;self.events=[];self.handles=[];self.context={};self.target=None
        self.cache={};self.calls={};self.pending_metrics=[];self.gradient_events=[];self.maps={};self.attention_metrics=[]
        self.trace_every=1
        manifest=[]
        for name,module in model.named_modules():
            selected=isinstance(module,(nn.Conv2d,nn.ConvTranspose2d,nn.Linear,nn.LayerNorm,nn.GroupNorm,nn.GELU))
            selected|=module.__class__.__name__ in ('MRFBlock','SelfAttentionBlock','DPTHead','DPT','CandidateProjection')
            if not selected:continue
            manifest.append({'name':name,'type':module.__class__.__name__,
                             'parameters':sum(p.numel() for p in module.parameters(recurse=False))})
            self.handles.append(module.register_forward_hook(self.make_hook(name)))
        # Attention may call forward_list directly, bypassing normal module hooks.
        # Wrap only for observation; call the original bound method exactly once.
        for name,module in model.named_modules():
            if hasattr(module,'compute_attention') and hasattr(module,'num_heads'):
                original=module.compute_attention
                def observed(qkv,*args,_original=original,_name=name,_heads=module.num_heads,_module=module,**kwargs):
                    if self.active and torch.is_tensor(qkv) and qkv.ndim==3:
                        b,n,width=qkv.shape
                        parts=qkv.detach().reshape(b,n,3,_heads,width//(3*_heads)).unbind(2)
                        for label,part in zip(('Q_before_RoPE','K_before_RoPE','V'),parts):
                            tokens=part.reshape(b,n,-1)
                            self.event('functional.'+_name+'.'+label,tokens,tokens)
                        if self.context['phase'].startswith('probe_'):
                            with torch.no_grad():
                                q,k=[part.transpose(1,2) for part in parts[:2]]
                                rope=kwargs.get('rope',args[1] if len(args)>1 else None)
                                if rope is not None:q,k=_module.apply_rope(q,k,rope)
                                indices=torch.linspace(0,n-1,min(16,n),device=q.device).long()
                                logits=q[:,:,indices,:].float()@k.float().transpose(-2,-1)/(q.shape[-1]**.5)
                                probs=logits.softmax(-1)
                                entropy=-(probs*probs.clamp_min(1e-12).log()).sum(-1)/math.log(n)
                                values=torch.stack((entropy.mean(),entropy.std(unbiased=False),probs.amax(-1).mean()))
                                self.attention_metrics.append((_name,indices.numel(),n,values))
                    output=_original(qkv,*args,**kwargs)
                    if self.active:self.event('functional.'+_name+'.attention_compute',qkv,output)
                    return output
                module.compute_attention=observed
        (self.path/'module_manifest.json').write_text(json.dumps(manifest,indent=2))
        model.backbone.patch_embed.proj.trace_sink=self.functional_hook

    def begin(self,epoch,phase,step,ids,target):
        self.active=True;self.events=[];self.calls={};self.pending_metrics=[];self.cache={}
        self.gradient_events=[];self.maps={};self.attention_metrics=[]
        self.context={'epoch':epoch,'phase':phase,'step':step,'ids':ids}
        self.target=target.detach()

    def _stats(self,t):
        # Full-tensor reductions, not sampled estimates. Nonfinite entries are explicitly flagged.
        x=t.detach().float().flatten()
        finite=torch.isfinite(x)
        safe=torch.where(finite,x,torch.zeros_like(x))
        return torch.stack((safe.mean(),safe.std(unbiased=False),safe.square().mean().sqrt(),
            safe.abs().max(),(safe==0).float().mean(),finite.float().mean()))

    def event(self,name,before,after):
        if not self.active:return
        a=first_tensor(before);b=first_tensor(after)
        if a is None or b is None:return
        metrics=[*self._stats(a).unbind(),*self._stats(b).unbind()]
        cosine=b.new_tensor(float('nan'),dtype=torch.float32)
        if a.shape==b.shape:
            u=a.detach().float().flatten();v=b.detach().float().flatten();s=max(1,(u.numel()+4095)//4096)
            cosine=F.cosine_similarity(u[::s],v[::s],dim=0)
        metrics.append(cosine)
        meta={'module':name,'input_shape':list(a.shape),'output_shape':list(b.shape),
              'input_dtype':str(a.dtype),'output_dtype':str(b.dtype),'device':str(b.device),
              'input_requires_grad':a.requires_grad,'output_requires_grad':b.requires_grad,
              'scope':'full-tensor reductions; same-shape cosine only is strided <=4096; nonfinite values replaced by zero for moments and flagged by finite_fraction'}
        if b.ndim==4 and b.shape[-1]>1 and b.shape[1]>1 and self.target is not None:
            # Geometry-guided statistics; these are feature energies, never Dice.
            energy=b.detach().float().square().mean(1,keepdim=True)
            mask=F.interpolate(self.target.float(),size=b.shape[-2:],mode='nearest')
            fg=(energy*mask).sum()/mask.sum().clamp_min(1)
            bg=(energy*(1-mask)).sum()/(1-mask).sum().clamp_min(1)
            edge=(F.max_pool2d(mask,3,1,1)-(-F.max_pool2d(-mask,3,1,1)))>0
            boundary=(energy*edge).sum()/edge.sum().clamp_min(1)
            metrics.extend((fg.sqrt(),bg.sqrt(),boundary.sqrt()))
        else:metrics.extend([b.new_tensor(float('nan'),dtype=torch.float32)]*3)
        self.pending_metrics.append(torch.stack(metrics));self.events.append(meta)
        self.calls[name]=self.calls.get(name,0)+1
        call=self.calls[name]
        if b.requires_grad:
            def watch(gradient,_name=name,_call=call):
                self.gradient_events.append((_name,_call,self._stats(gradient)))
            b.register_hook(watch)
        # Per-image exact scalar moments for every observed output.
        if b.ndim>=2 and b.shape[0]==len(self.context['ids']):
            z=b.detach().float().flatten(1)
            self.events[-1]['_image_stats_tensor']=torch.stack((z.mean(1),z.std(1,unbiased=False),z.square().mean(1).sqrt(),z.amin(1),z.amax(1)),1)
        # Spatial summaries for fixed validation probes only; never full 384-channel dumps.
        wanted=name in {'backbone.patch_embed.proj','backbone.blocks.0','backbone.blocks.2','backbone.blocks.5',
            'backbone.blocks.8','backbone.blocks.11','head','functional.decoder.concat',''} or name.startswith('head.scratch.layer') and name.endswith('_rn')
        if self.context['phase'].startswith('probe_') and wanted:
            feature=b.detach().float()
            if feature.ndim==3 and self.target is not None:
                h,w=self.target.shape[-2]//8,self.target.shape[-1]//8
                if feature.shape[1]>=h*w:feature=feature[:,-h*w:,:].transpose(1,2).reshape(feature.shape[0],-1,h,w)
            if feature.ndim==4:
                summary=torch.cat((feature.mean(1,keepdim=True),feature.square().mean(1,keepdim=True).sqrt()),1)
                if max(summary.shape[-2:])>64:summary=F.adaptive_avg_pool2d(summary,(min(64,summary.shape[-2]),min(64,summary.shape[-1])))
                self.maps[name or 'model_logits_summary']=summary[0].half().cpu().numpy()

    def functional_hook(self,name,x,y):self.event('functional.patch_projection.'+name,x,y)

    def make_hook(self,name):
        def hook(module,inputs,output):
            if not self.active:return
            self.event(name,inputs,output)
            if name=='backbone.blocks.0.norm1':
                self.cache['ln_in']=first_tensor(inputs).detach().clone()
                self.cache['ln_out']=first_tensor(output).detach().clone()
            if name=='backbone.blocks.0':self.cache['block0']=first_tensor(output).detach().clone()
            if name=='backbone.patch_embed.proj':self.cache['projection']=first_tensor(output).detach().clone()
            if name=='deform_offset_conv':
                raw=first_tensor(output)
                self.event('functional.LGA.tanh_offsets_range2',raw,raw.tanh()*2)
            if name=='head' and isinstance(output,tuple) and isinstance(output[1],dict):
                context=output[1]
                for i,path in enumerate(context.get('paths',[])):
                    self.event(f'functional.decoder.aligned_resize_path{i}',context['aligned'][i],path)
                if 'fused' in context:self.event('functional.decoder.concat',context['paths'][0],context['fused'])
        return hook

    def finish(self):
        self.active=False
        if self.pending_metrics:
            values=torch.stack(self.pending_metrics).detach().cpu().tolist()
            image_entries=[(i,e.pop('_image_stats_tensor')) for i,e in enumerate(self.events) if '_image_stats_tensor' in e]
            if image_entries:
                image_values=torch.stack([v for _,v in image_entries]).detach().cpu().tolist()
                for (i,_),nums in zip(image_entries,image_values):
                    self.events[i]['per_image_output_stats']=[{'id':ident,**dict(zip(('mean','std','rms','min','max'),vals))}
                        for ident,vals in zip(self.context['ids'],nums)]
            keys=[f'{side}_{name}' for side in ('input','output') for name in ('mean','std','rms','absmax','zero_fraction','finite_fraction')]
            keys+=['same_shape_cosine','foreground_feature_rms','background_feature_rms','boundary_feature_rms']
            invalid=[]
            with gzip.open(self.path/'activation_trace.jsonl.gz','at',encoding='utf-8',compresslevel=1) as f:
                for event,nums in zip(self.events,values):
                    f.write(json.dumps({**self.context,**event,**{k:v if math.isfinite(v) else None for k,v in zip(keys,nums)}},ensure_ascii=False)+'\n')
                    if nums[5]<1 or nums[11]<1:invalid.append(event['module'])
            if invalid:raise FloatingPointError('Nonfinite activations in '+str(invalid))
        if self.gradient_events:
            values=torch.stack([e[2] for e in self.gradient_events]).detach().cpu().tolist()
            with gzip.open(self.path/'backward_trace.jsonl.gz','at',encoding='utf-8',compresslevel=1) as f:
                for (name,call,_),nums in zip(self.gradient_events,values):
                    f.write(json.dumps({**self.context,'module':name,'call':call,
                        **dict(zip(('gradient_mean','gradient_std','gradient_rms','gradient_absmax','gradient_zero_fraction','gradient_finite_fraction'),nums))},ensure_ascii=False)+'\n')
                    if nums[5]<1:raise FloatingPointError('Nonfinite activation gradient at '+name)
        if self.maps:
            folder=self.path/'probe_maps'/f"epoch{self.context['epoch']:03d}"/self.context['phase']
            folder.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(folder/f"index{self.context['step']:04d}.npz",**self.maps)
            with (self.path/'probe_maps_manifest.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps({**self.context,'maps':list(self.maps),'channels':['channel_mean','channel_rms'],
                    'scope':'float16 spatial summaries <=64x64, not full features'})+'\n')
        if self.attention_metrics:
            numbers=torch.stack([x[3] for x in self.attention_metrics]).cpu().tolist()
            with (self.path/'attention_probe.jsonl').open('a',encoding='utf-8') as f:
                for (name,nq,nk,_),nums in zip(self.attention_metrics,numbers):
                    f.write(json.dumps({**self.context,'module':name,'query_count':nq,'key_count':nk,
                        'normalized_entropy_mean':nums[0],'normalized_entropy_std':nums[1],
                        'mean_max_attention':nums[2],
                        'scope':'sampled queries, all keys; global QK attention after RoPE, excludes LGA additive local correction'})+'\n')
        self.pending_metrics=[];self.events=[]
        return dict(self.cache)

    def parameter_gradients(self,epoch,step):
        names=[];values=[];shapes=[]
        for name,p in self.model.named_parameters():
            if not p.requires_grad:continue
            names.append(name);shapes.append(list(p.shape))
            g=p.grad
            values.append(torch.stack((p.detach().float().norm(),
                g.detach().float().norm() if g is not None else p.new_tensor(-1.),
                p.detach().float().abs().max())))
        numeric=torch.stack(values).cpu().tolist()
        with gzip.open(self.path/'parameter_gradients.jsonl.gz','at',encoding='utf-8',compresslevel=1) as f:
            f.write(json.dumps({'epoch':epoch,'step':step,'scope':'every traced training step; default every step',
                'parameters':[{'name':name,'shape':shape,'weight_norm':v[0],
                    'gradient_norm':v[1] if v[1]>=0 else None,'weight_absmax':v[2]}
                    for name,shape,v in zip(names,shapes,numeric)]})+'\n')


def gradient_record(model):
    projection=model.backbone.patch_embed.proj
    values={};tensors=[];names=[]
    for name,p in projection.named_parameters():
        if p.grad is not None:
            names.append(name);tensors.append(p.grad.detach().float().norm())
    if tensors:values=dict(zip(names,torch.stack(tensors).cpu().tolist()))
    all_grad=[p.grad.detach().float().norm() for p in model.parameters() if p.grad is not None]
    total=float(torch.stack(all_grad).norm().cpu()) if all_grad else 0.
    return {'projection_grad_norms':values,'global_grad_norm':total}


def make_probe_batch(dataset,index,device):
    image,target,meta=dataset[index][:3]
    return image.unsqueeze(0).to(device),target.unsqueeze(0).to(device),meta


@torch.no_grad()
def paired_probe(model,dataset,recorder,epoch,device,n=8):
    indices=sorted(set(round(i*(len(dataset)-1)/max(min(n,len(dataset))-1,1)) for i in range(min(n,len(dataset)))))
    p=model.backbone.patch_embed.proj;was_training=model.training;model.eval()
    rows=[];diagnostics=[]
    with torch.random.fork_rng(devices=[device.index or 0] if device.type=='cuda' else []):
        for index in indices:
            image,target,meta=make_probe_batch(dataset,index,device);pair={}
            for mode in ['on','base']+p.probe_modes:
                p.set_mode(mode);p.reset_diagnostics()
                recorder.begin(epoch,'probe_'+mode,index,[meta['id']],target)
                logits=model(image);cache=recorder.finish();metrics=p.diagnostics(stop=True)
                if mode=='on':diagnostics.append(metrics)
                pair[mode]=(logits.clone(),cache)
            on,a=pair['on'];base,b=pair['base'];pred=on.sigmoid()>.5;bp=base.sigmoid()>.5;gt=target>.5
            def dice(x):return float(((2*(x & gt).sum()+1e-6)/(x.sum()+gt.sum()+1e-6)).cpu())
            def rel(x,y):return float(((x-y).float().square().mean().sqrt()/y.float().square().mean().sqrt().clamp_min(1e-12)).cpu())
            count=a['projection'].shape[-2]*a['projection'].shape[-1]
            def patch(t):return t.reshape(1,-1,t.shape[-1])[:,-count:,:]
            ni,nib=patch(a['ln_in']),patch(b['ln_in']);norm=model.backbone.blocks[0].norm1
            za=F.layer_norm(ni,norm.normalized_shape,None,None,norm.eps);zb=F.layer_norm(nib,norm.normalized_shape,None,None,norm.eps)
            row={'id':meta['id'],'index':index,'dice_on':dice(pred),'dice_base':dice(bp),
                'changed_pixel_fraction':float((pred!=bp).float().mean()),
                'projection_relative_rms':rel(a['projection'],b['projection']),
                'ln_input_relative_rms':rel(ni,nib),'ln_output_relative_rms':rel(patch(a['ln_out']),patch(b['ln_out'])),
                'ln_no_affine_relative_rms':rel(za,zb),'block0_relative_rms':rel(patch(a['block0']),patch(b['block0'])),
                'logits_relative_rms':rel(on,base)}
            for mode in p.probe_modes:
                logits=pair[mode][0];mask=logits.sigmoid()>.5
                row['dice_'+mode]=dice(mask)
                row['on_'+mode+'_logits_relative_rms']=rel(on,logits)
                row['on_'+mode+'_changed_pixel_fraction']=float((pred!=mask).float().mean())
            rows.append(row)
    p.set_mode('on');p.collect=False;model.train(was_training)
    with (recorder.path/'paired_probe.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps({'epoch':epoch,'split':'val_fixed_probe_not_full_val','n':len(rows),
                            'rows':rows,'candidate_diagnostics':diagnostics},ensure_ascii=False)+'\n')
    return rows
