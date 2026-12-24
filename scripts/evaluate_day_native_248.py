"""Fixed-mask actual day evaluation with independent per-camera intrinsics.
Public complete-photo holdouts and owner color-only holdout kept separate."""
import argparse,json,numpy as np,torch
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
import train_photoreal_adaptive as base
p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('out',type=Path);p.add_argument('models',nargs='+');p.add_argument('--side',type=int,default=640);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
m=json.load(open(a.dataset/'manifest.json'));S=a.side;torch.set_num_threads(3);bg=np.array([.42,.44,.47],np.float32);rows=[]
for v in m['views']:
 if v['role']!='holdout':continue
 K0=np.array(v['K']);w,h=v['size'];K=np.array([[K0[0,0]*S/w,0,(K0[0,2]+.5)*S/w-.5],[0,K0[1,1]*S/h,(K0[1,2]+.5)*S/h-.5],[0,0,1]],np.float32);V=np.eye(4,dtype=np.float32);V[:3,:3]=Rotation.from_quat(np.array(v['quatWXYZ'])[[1,2,3,0]]).as_matrix();V[:3,3]=np.array(v['translation']);name=v['name'];row=(name,V,K,a.dataset/'holdout/images'/name,a.dataset/'holdout/masks'/(Path(name).stem+'.png'),v);rows.append(row)
models=[(Path(f).stem,base.load(f,'cpu')[0]) for f in a.models];rec=[]
for row in rows:
 target,mask=base.get_image(row,S,'cpu');target=target.numpy();mask=mask.numpy();r={'photoId':row[-1]['photoId'],'provenance':row[-1]['provenance'],'eligiblePixels':int(mask.sum()),'models':{}};fixed=None
 for name,model in models:
  with torch.no_grad():im,tr,_=base.render(model,row,S,'cpu','cpu',2)
  pred=im.numpy();trans=tr.numpy();alpha=1-trans;straight=np.clip((pred-trans[...,None]*bg)/np.maximum(alpha[...,None],1e-6),0,1)
  if fixed is None:fixed=mask&(alpha>.65)
  sky=(np.indices(mask.shape)[0]<S*.23)&~mask;mae=lambda arr,k:float(abs(arr-target)[k].mean()) if k.any() else None
  r['models'][name]={'fixedColorMAE':mae(straight,fixed),'fixedCompositeMAE':mae(pred,fixed),'allStaticCompositeMAE':mae(pred,mask),'allStaticCoverage':float((alpha[mask]>.5).mean()),'upperSkyOpacity':float(alpha[sky].mean())}
  Image.fromarray(np.uint8(np.clip(pred,0,1)*255+.5)).resize((S,int(S*.75)),Image.Resampling.LANCZOS).save(a.out/(row[0]+'-'+name+'.jpg'),quality=92)
 Image.fromarray(np.uint8(target*255+.5)).resize((S,int(S*.75)),Image.Resampling.LANCZOS).save(a.out/(row[0]+'-reference.jpg'),quality=92);rec.append(r);print(r,flush=True)
agg={}
for tag in ['public','owner']:
 data=[r for r in rec if r['provenance']==tag]
 agg[tag]={n:{k:float(np.mean([r['models'][n][k] for r in data])) for k in data[0]['models'][n]} for n,_ in models}
json.dump({'views':rec,'aggregate':agg,'limits':'Fixed eligible mask support-conditioned by initial geometry; public photos withheld entirely, owner holdout previously used for calibration only. Private images remain local.'},open(a.out/'metrics.json','w'),indent=2);print(agg,flush=True)
