import argparse,csv,json,math,sys
from pathlib import Path
import cv2,numpy as np,torch
from torch.utils.data import DataLoader
from model import build
from dataset import FolderDataset,ResizeAndNormalize
from variant import CONFIG
def hd95(a,b):
 a=(a>0).astype(np.uint8);b=(b>0).astype(np.uint8)
 if not a.any() or not b.any():return float('inf')
 ca=cv2.findContours(a,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0];cb=cv2.findContours(b,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
 pa=np.concatenate([x[:,0,:] for x in ca]);pb=np.concatenate([x[:,0,:] for x in cb])
 da=np.sqrt(((pa[:,None]-pb[None])**2).sum(2)).min(1);db=np.sqrt(((pb[:,None]-pa[None])**2).sum(2)).min(1)
 return float(np.percentile(np.r_[da,db],95))
def main():
 p=argparse.ArgumentParser();p.add_argument('--data-root',required=True);p.add_argument('--dataset',choices=['BUSI','TN3K'],required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 out=Path(a.output);out.mkdir(parents=True,exist_ok=False);dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 m=build(CONFIG['backbone'],CONFIG['enhanced'],42,CONFIG['pretrained'],True).to(dev);o=torch.load(a.checkpoint,map_location=dev,weights_only=False);m.load_state_dict(o['model'],strict=True);m.eval()
 ds=FolderDataset(str(Path(a.data_root)/a.dataset),'test','img','mask',mask_ext=('.jpg' if a.dataset=='TN3K' else '.png'),transform=ResizeAndNormalize((256,256)),strict_pair=True);ld=DataLoader(ds,batch_size=1,num_workers=4)
 rows=[]
 with torch.no_grad():
  for x,y,meta in ld:
   q=m(x.to(dev)).sigmoid();pr=(q>.5).cpu().numpy()[0,0];gt=(y>.5).numpy()[0,0];inter=(pr&gt).sum();d=(2*inter+1e-7)/(pr.sum()+gt.sum()+1e-7);u=(inter+1e-7)/((pr|gt).sum()+1e-7);rows.append({'id':meta['id'][0],'dice':d,'iou':u,'hd95':hd95(pr,gt)})
 with (out/'test_metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 fin=[r['hd95'] for r in rows if math.isfinite(r['hd95'])];(out/'summary.json').write_text(json.dumps({'n':len(rows),'dice':float(np.mean([r['dice'] for r in rows])),'iou':float(np.mean([r['iou'] for r in rows])),'hd95_finite_mean':float(np.mean(fin)),'hd95_inf_count':len(rows)-len(fin)},indent=2))
if __name__=='__main__':main()
