"""Compare exact frozen foliage masks with fixed baseline-supported region.
Overall sky opacity not meaningful because neighbors include real architecture."""
import argparse,json,numpy as np,torch
from pathlib import Path
from PIL import Image
import train_photoreal_adaptive as base
p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('out',type=Path);p.add_argument('models',nargs='+');p.add_argument('--side',type=int,default=640);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);torch.set_num_threads(3);S=a.side;rows,m=base.data(a.dataset,'holdout',S);bg=np.array([.42,.44,.47],np.float32);models=[(Path(f).stem,base.load(f,'cpu')[0]) for f in a.models];rec=[]
for row in rows:
 im=Image.open(row[3]).convert('RGBA').resize((S,S),Image.Resampling.LANCZOS);a0=np.asarray(im,dtype=np.float32)/255;target=a0[:,:,:3];mask=a0[:,:,3]>.99;r={'id':row[-1]['photoId'],'name':row[0],'eligiblePixels':int(mask.sum()),'models':{}};fixed=None
 for name,model in models:
  with torch.no_grad():im,tr,_=base.render(model,row,S,'cpu','cpu',2)
  pred=im.numpy();t=tr.numpy();alpha=1-t;straight=np.clip((pred-t[...,None]*bg)/np.maximum(alpha[...,None],1e-6),0,1)
  if fixed is None:fixed=mask&(alpha>.6)
  mae=lambda v,ms:float(abs(v-target)[ms].mean()) if ms.any() else None
  r['models'][name]={'fixedColorMAE':mae(straight,fixed),'fixedCompositeMAE':mae(pred,fixed),'foliageCompositeMAE':mae(pred,mask),'foliageCoverage':float(np.mean(alpha[mask]>.5))}
  Image.fromarray(np.uint8(np.clip(pred,0,1)*255+.5)).save(a.out/(row[0]+'-'+name+'.jpg'),quality=92)
 Image.fromarray(np.uint8(target*255+.5)).save(a.out/(row[0]+'-reference.jpg'),quality=92);rec.append(r);print(r,flush=True)
agg={n:{k:float(np.mean([r['models'][n][k] for r in rec if r['models'][n][k] is not None])) for k in rec[0]['models'][n]} for n,_ in models};json.dump({'views':rec,'aggregate':agg,'limits':'Fixed baseline-supported foliage mask from frozen whole-photo holdouts. Other static surfaces deliberately retained; no global alpha leakage measure. Actual browser comparative needed.'},open(a.out/'metrics.json','w'),indent=2);print(agg,flush=True)
