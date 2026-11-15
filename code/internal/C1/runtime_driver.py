import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
from candidate_config import KIND
from diagnostics import Recorder,gradient_record,paired_probe
from audit_data import audit_datasets,batch_record


def dump(path,obj):
    path=Path(path);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)


def fingerprint(model):
    h=hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):
        h.update(name.encode());h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def evaluate(E,model,loader,device,epoch,recorder=None):
    model.eval();p=model.backbone.patch_embed.proj;p.set_mode('on')
    rows=[];diag=[];probabilities=[];predictions=[];truths=[]
    for index,batch in enumerate(loader):
        image,target,meta,hr=E.unpack(batch,device)
        p.reset_diagnostics()
        traced=recorder is not None and (index%recorder.trace_every==0 or index==len(loader)-1)
        if traced:
            recorder.begin(epoch,'val_full_on',index,list(meta['id']),target)
        logits=model(image,highres=hr)
        if traced:recorder.finish()
        if recorder is not None:
            batch_record(recorder.path/'batch_trace.jsonl',epoch,index,'val',image,target,logits,meta)
        diag.append(p.diagnostics(stop=True))
        d,i=E.batch_scores(logits,target)
        pred=(logits.sigmoid()>.5).cpu().numpy();truth=(target>.5).cpu().numpy()
        probabilities.append(logits.sigmoid().cpu().numpy().astype(np.float16))
        predictions.append(pred.astype(np.uint8));truths.append(truth.astype(np.uint8))
        for k,name in enumerate(meta['id']):
            hd=E.hd95(pred[k,0],truth[k,0])
            rows.append({'id':name,'img_path':meta['img_path'][k],'dice':float(d[k]),'iou':float(i[k]),
                'hd95':hd if math.isfinite(hd) else None,'hd95_is_inf':int(not math.isfinite(hd)),
                'empty_prediction':int(not pred[k,0].any()),'empty_gt':int(not truth[k,0].any())})
    if not rows or len({x['id'] for x in rows})!=len(rows):raise RuntimeError('Empty val or repeated IDs')
    numeric={key:float(np.mean([x[key] for x in diag])) for key in diag[0]
             if isinstance(diag[0][key],(int,float))}
    # Correct across-image variance: use per-image means accumulated over all val images.
    for key in list(numeric):
        if key.endswith('_image_mean'):
            second=key+'_square'
            if second in numeric:
                numeric[key.removesuffix('_image_mean')+'_between_images_std']=max(0.,numeric[second]-numeric[key]**2)**.5
    finite=[x['hd95'] for x in rows if x['hd95'] is not None]
    return {'dice':float(np.mean([x['dice'] for x in rows])), 'iou':float(np.mean([x['iou'] for x in rows])),
        'hd95_finite_mean':float(np.mean(finite)) if finite else None,'hd95_inf_count':sum(x['hd95_is_inf'] for x in rows),
        'empty_prediction_count':sum(x['empty_prediction'] for x in rows),'n':len(rows),
        'candidate_whole_val_mean':numeric,'rows':rows,
        '_archive':{'ids':np.asarray([x['id'] for x in rows]),
                    'probability_float16':np.concatenate(probabilities,0),
                    'prediction_binary_exact':np.concatenate(predictions,0),
                    'gt_binary_exact':np.concatenate(truths,0)}}


def train(E):
    args=E.parser(True).parse_args()
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=E.build_model(args).to(device)
    trainloader=E.make_loader(args,'train',False);valloader=E.make_loader(args,'val',False)
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=args.lr,weight_decay=args.weight_decay)
    criterion=torch.nn.BCEWithLogitsLoss()
    save=Path(args.save_dir);ckpt=save/'ckpts'
    if (ckpt/'best.pth').exists() or (save/'train_steps.jsonl').exists():raise FileExistsError('Refusing overwrite')
    ckpt.mkdir(parents=True,exist_ok=True)
    recorder=Recorder(model,save/'diagnostics')
    recorder.trace_every=args.trace_every
    rng_before_audit=torch.get_rng_state().clone()
    manifest=audit_datasets(trainloader.dataset,valloader.dataset,save/'diagnostics/data_audit')
    if not torch.equal(rng_before_audit,torch.get_rng_state()):raise RuntimeError('Data audit consumed model RNG')
    configuration=E.config(args)
    initial_projection=model.backbone.patch_embed.proj.weight.detach().clone()
    dump(save/'experiment_config.json',configuration)
    dump(save/'environment.json',{'torch':torch.__version__,'cuda':torch.version.cuda,'seed':args.seed,
        'device':str(device),'trainable':sum(p.numel() for p in model.parameters() if p.requires_grad),
        'trace_every':args.trace_every,'logging_profile':'deep_full_tensor_v2',
        'opencv':E.cv2.__version__,'numpy':np.__version__,
        'data_audit_torch_rng_unchanged':True,
        'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
        'cudnn_benchmark':torch.backends.cudnn.benchmark,
        'cudnn_deterministic':torch.backends.cudnn.deterministic,
        'recipe':'full unfrozen AdamW BCE lr/wd1e-4 bs4 50 epochs; no new auxiliary loss'})
    print('[Config]',configuration,'trainable',sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)
    best=-1.
    for epoch in range(1,args.epochs+1):
        model.train();losses=[];start=time.time();seen_ids=[]
        selected=set(range(0,len(trainloader),args.trace_every))|{len(trainloader)-1}
        for step,batch in enumerate(tqdm(trainloader,desc=f'[Train {epoch}]',leave=False)):
            image,target,meta,hr=E.unpack(batch,device)
            seen_ids.extend(meta['id'])
            optimizer.zero_grad(set_to_none=True)
            model.backbone.patch_embed.proj.reset_diagnostics()
            if step in selected:
                recorder.begin(epoch,'train',step,list(meta['id']),target)
            try:logits=model(image,highres=hr)
            except Exception:
                if recorder.active:recorder.finish()
                raise
            loss=criterion(logits,target)+model.auxiliary_loss(target)
            if not torch.isfinite(loss):
                if recorder.active:recorder.finish()
                raise FloatingPointError('Nonfinite loss')
            loss.backward()
            grad=gradient_record(model)
            if not math.isfinite(grad['global_grad_norm']):
                if recorder.active:recorder.finish()
                raise FloatingPointError('Nonfinite gradients')
            if step in selected:
                recorder.parameter_gradients(epoch,step)
                recorder.finish()
            candidate=model.backbone.patch_embed.proj.diagnostics(stop=True)
            before_update={n:p.detach().clone() for n,p in model.backbone.patch_embed.proj.named_parameters()}
            optimizer.step();losses.append(float(loss.detach()))
            update_names=[];update_values=[]
            for name,p in model.backbone.patch_embed.proj.named_parameters():
                old=before_update[name]
                update_names.append(name);update_values.append(torch.stack(((p.detach()-old).float().norm(),old.float().norm())))
            updates={name:{'absolute_update_norm':v[0],'previous_weight_norm':v[1],
                        'relative_update_norm':v[0]/v[1] if v[1]>1e-12 else None}
                     for name,v in zip(update_names,torch.stack(update_values).cpu().tolist())}
            batch_record(save/'diagnostics/batch_trace.jsonl',epoch,step,'train',image,target,logits,meta,losses[-1])
            with (save/'train_steps.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps({'epoch':epoch,'step':step,'loss':losses[-1],
                    'lr':optimizer.param_groups[0]['lr'],**grad,'candidate':candidate,'actual_projection_updates':updates})+'\n')
        all_ids=[Path(ip).stem for ip,_ in trainloader.dataset.pairs]
        with (save/'diagnostics/epoch_coverage.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps({'epoch':epoch,'dataset_count':len(all_ids),'processed_count':len(seen_ids),
                'unique_processed_count':len(set(seen_ids)),'drop_last':trainloader.drop_last,
                'not_processed_this_epoch':sorted(set(all_ids)-set(seen_ids))},ensure_ascii=False)+'\n')
        val=evaluate(E,model,valloader,device,epoch,recorder)
        isbest=val['dice']>best
        E.save_ckpt(ckpt/'latest.pth',model,args,epoch,val['dice'],val['iou'])
        if isbest:
            best=val['dice'];E.save_ckpt(ckpt/'best.pth',model,args,epoch,val['dice'],val['iou'])
        maps=save/'diagnostics/validation_predictions';maps.mkdir(exist_ok=True)
        np.savez_compressed(maps/'latest.npz',**val['_archive'])
        dump(maps/'latest_meta.json',{'epoch':epoch,'split':'val','n':val['n'],'dice':val['dice'],
            'note':'probabilities are float16; saved binary masks preserve the original float32 >0.5 decision exactly'})
        if isbest:
            np.savez_compressed(maps/'best.npz',**val['_archive'])
            dump(maps/'best_meta.json',{'epoch':epoch,'split':'val','n':val['n'],'dice':val['dice']})
        record={'epoch':epoch,'train_loss':float(np.mean(losses)),**{k:v for k,v in val.items() if k not in ('rows','_archive')},
                'is_best':isbest,'elapsed_seconds':time.time()-start,
                'base_projection_drift_from_initial':float(((model.backbone.patch_embed.proj.weight-initial_projection).norm()/initial_projection.norm()).detach().cpu())}
        with (save/'epoch_summary.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record)+'\n')
        with (save/'validation_cases.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps({'epoch':epoch,'split':'val','rows':val['rows']},ensure_ascii=False)+'\n')
        print(f"[Epoch {epoch}] loss={record['train_loss']:.6f} val_dice={val['dice']:.6f} val_iou={val['iou']:.6f} best={best:.6f}",flush=True)
        if epoch==1 or epoch%5==0 or isbest:
            probe_start=time.time()
            before=fingerprint(model)
            paired_probe(model,valloader.dataset,recorder,epoch,device,args.probe_images)
            if fingerprint(model)!=before:raise RuntimeError('Probe mutated model state')
            with (save/'diagnostics/probe_timing.jsonl').open('a') as f:
                f.write(json.dumps({'epoch':epoch,'elapsed_seconds':time.time()-probe_start})+'\n')
    print('[Summary] Best Val Dice =',best,flush=True)
    dump(save/'TRAIN_COMPLETE.json',{'epochs':args.epochs,'best_val_dice':best,'test_evaluated':False})


@torch.no_grad()
def test(E):
    args=E.parser(False).parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=E.build_model(args).to(device).eval()
    obj=E.load_checked(model,args.ckpt,E.config(args),device)
    projection=model.backbone.patch_embed.proj
    projection.set_mode(args.candidate_eval_mode)
    sha=E.checkpoint_sha256(args.ckpt);state=fingerprint(model)
    loader=E.make_loader(args,'test',False)
    out=Path(args.save_root)/f'{args.dataset}_{args.candidate_eval_mode}_{sha[:12]}'
    out.mkdir(parents=True,exist_ok=False)
    rows=[];diagnostics=[]
    for batch in tqdm(loader,desc='[Test]'):
        image,target,meta,hr=E.unpack(batch,device)
        projection.reset_diagnostics();logits=model(image,highres=hr)
        diagnostics.append(projection.diagnostics(stop=True));d,i=E.batch_scores(logits,target)
        pred=(logits.sigmoid()>.5).cpu().numpy();gt=(target>.5).cpu().numpy()
        for k,name in enumerate(meta['id']):
            hd=E.hd95(pred[k,0],gt[k,0])
            rows.append({'id':name,'dice':float(d[k]),'iou':float(i[k]),'hd95':hd,
                'hd95_is_inf':int(not math.isfinite(hd)),'empty_prediction':int(not pred[k,0].any())})
    assert rows and len({x['id'] for x in rows})==len(rows)
    assert state==fingerprint(model) and sha==E.checkpoint_sha256(args.ckpt)
    with (out/'test_metrics.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    finite=[x['hd95'] for x in rows if math.isfinite(x['hd95'])]
    summary={'candidate_kind':KIND,'candidate_eval_mode':args.candidate_eval_mode,'n':len(rows),
        'dice':float(np.mean([x['dice'] for x in rows])),'iou':float(np.mean([x['iou'] for x in rows])),
        'hd95_finite_mean':float(np.mean(finite)) if finite else None,
        'hd95_inf_count':len(rows)-len(finite),'empty_prediction_count':sum(x['empty_prediction'] for x in rows),
        'checkpoint_path':str(Path(args.ckpt).resolve()),'checkpoint_epoch':obj['epoch'],'checkpoint_val_dice':obj['val_dice'],'checkpoint_sha256':sha,
        'state_unchanged':True,'experiment_config':obj['experiment_config']}
    dump(out/'summary.json',summary);dump(out/'candidate_diagnostics.json',diagnostics)
    print('[Test Summary]',summary,flush=True)
