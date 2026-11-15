"""Deterministic provenance and preprocessing audit; never changes returned samples."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import torch


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def array_stats(a):
    x=np.asarray(a)
    return {'shape':list(x.shape),'dtype':str(x.dtype),'min':float(x.min()),'max':float(x.max()),
        'mean':float(x.mean()),'std':float(x.std()),'finite_fraction':float(np.isfinite(x).mean())}


def audit_datasets(train,val,path):
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    summary={};groups={}
    for split,dataset in [('train',train),('val',val)]:
        ids=[]
        with (path/f'{split}_preprocessing.jsonl').open('x',encoding='utf-8') as f:
            for index,(ip,mp) in enumerate(dataset.pairs):
                image=cv2.imread(ip,cv2.IMREAD_COLOR);mask=cv2.imread(mp,cv2.IMREAD_GRAYSCALE)
                if image is None or mask is None:raise RuntimeError(f'Unreadable pair {ip}, {mp}')
                img_t,mask_t,meta=dataset[index][:3]
                ident=meta['id'];ids.append(ident)
                ih,mh=sha(ip),sha(mp);groups.setdefault(ih,[]).append({'split':split,'id':ident,'path':ip})
                y=mask_t.numpy()[0]>0.5;where=np.argwhere(y)
                count,labels,stats,centroids=cv2.connectedComponentsWithStats(y.astype(np.uint8),8)
                components=sorted(stats[1:,cv2.CC_STAT_AREA].tolist(),reverse=True)
                row={'split':split,'index':index,'id':ident,'img_path':ip,'mask_path':mp,
                    'image_sha256':ih,'mask_sha256':mh,'raw_bgr':array_stats(image),
                    'raw_rgb_channel_means':image[:,:,::-1].mean((0,1)).tolist(),
                    'normalized_rgb_channel_means':img_t.mean((1,2)).tolist(),
                    'normalized_rgb_channel_stds':img_t.std((1,2),unbiased=False).tolist(),
                    'raw_mask':array_stats(mask),'raw_mask_unique_values':np.unique(mask).tolist(),
                    'raw_image_mask_same_hw':image.shape[:2]==mask.shape[:2],
                    'rgb_channels_identical':bool(np.array_equal(image[:,:,0],image[:,:,1]) and np.array_equal(image[:,:,1],image[:,:,2])),
                    'normalized_rgb_tensor':array_stats(img_t.numpy()),'binary_mask_tensor':array_stats(mask_t.numpy()),
                    'foreground_pixels_after_resize':int(y.sum()),'foreground_fraction_after_resize':float(y.mean()),
                    'bbox_yx_after_resize':[*where.min(0).tolist(),*where.max(0).tolist()] if len(where) else None,
                    'component_areas_after_resize':components,
                    'empty_foreground_after_resize':not bool(y.any()),
                    'preprocess':{'image_read':'cv2 BGR uint8 -> RGB -> PIL bicubic antialias -> float/255 -> ImageNet normalization',
                        'target_hw':list(dataset.transform.size),'mask_resize':'nearest','mask_threshold':dataset.transform.thr,
                        'mean':list(dataset.transform.mean),'std':list(dataset.transform.std),'augmentation':'none in current source dataset'}}
                f.write(json.dumps(row,ensure_ascii=False)+'\n')
        if len(set(ids))!=len(ids):raise RuntimeError(f'Duplicate sample IDs within {split}')
        summary[split]={'n':len(ids),'ordered_ids_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest()}
    summary['identical_image_groups']=[v for v in groups.values() if len(v)>1]
    (path/'dataset_manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    return summary


@torch.no_grad()
def batch_record(path,epoch,step,phase,image,target,logits,meta,loss=None):
    pred=logits.sigmoid()>.5;gt=target>.5
    flat=image.detach().float().flatten(1)
    probs=logits.detach().float().sigmoid().flatten(1)
    ce=torch.nn.functional.binary_cross_entropy_with_logits(logits.detach(),target,reduction='none').flatten(1).mean(1)
    inter=(pred & gt).flatten(1).sum(1);ps=pred.flatten(1).sum(1);gs=gt.flatten(1).sum(1)
    rows=torch.stack((flat.mean(1),flat.std(1,unbiased=False),flat.square().mean(1).sqrt(),flat.amin(1),flat.amax(1),
        torch.isfinite(flat).float().mean(1),probs.mean(1),probs.amin(1),probs.amax(1),
        gs.float(),ps.float(),(2*inter+1e-6)/(ps+gs+1e-6),
        (inter+1e-6)/(ps+gs-inter+1e-6),ce),1).cpu().tolist()
    keys=['normalized_input_mean','normalized_input_std','normalized_input_rms','normalized_input_min','normalized_input_max',
          'input_finite_fraction','probability_mean','probability_min','probability_max',
          'gt_pixels','predicted_pixels','dice','iou','per_image_bce']
    with Path(path).open('a',encoding='utf-8') as f:
        f.write(json.dumps({'epoch':epoch,'step':step,'phase':phase,'batch_loss':loss,
            'image_shape':list(image.shape),'target_shape':list(target.shape),
            'samples':[{'id':name,'img_path':meta['img_path'][i],'mask_path':meta['mask_path'][i],**dict(zip(keys,rows[i]))}
                       for i,name in enumerate(meta['id'])]},ensure_ascii=False)+'\n')
