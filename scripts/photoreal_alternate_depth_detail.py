"""Depth-verified actual daytime/night skyline color, evaluated at completely
withheld alternate-lighting cameras in the rigidly aligned common world.
Assumed geographic pivot is not a surveyed alignment."""
import argparse,functools,json,math
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image
import train_photoreal_adaptive as base
import photoreal_depth_detail as mod

def main():
 p=argparse.ArgumentParser();p.add_argument('lighting',type=Path);p.add_argument('far',type=Path);p.add_argument('farManifest',type=Path);p.add_argument('rigid',type=Path);p.add_argument('out',type=Path);p.add_argument('--side',type=int,default=768);a=p.parse_args();S=a.side;cv2.setNumThreads(1);torch.set_num_threads(4)
 O=np.asarray(json.load(open(a.farManifest))['worldOriginM']);rigid=json.load(open(a.rigid))['results'];bg=np.array([.42,.44,.47],np.float32)
 yy,xx=np.meshgrid(np.arange(S,dtype=np.float32),np.arange(S,dtype=np.float32),indexing='ij')
 for mode in ['day','night']:
  out=a.out/mode;out.mkdir(parents=True,exist_ok=True);root=a.lighting/mode;train,m=base.data(root,'train',S);held,_=base.data(root,'holdout',S)
  assert not {r[-1]['photoId'] for r in train}&{r[-1]['photoId'] for r in held}
  W=np.asarray(rigid[mode]['worldFromRelativeModel']);pivot=np.asarray(rigid[mode]['pivotWorldM'])
  def local(row):
   row=list(row);row[1]=row[1].copy();r=row[1][:3,:3];C=np.asarray(row[-1]['cameraWorldM']);Cnew=pivot+W@(C-pivot);Rnew=r@W.T;row[1][:3,:3]=Rnew;row[1][:3,3]=-Rnew@(Cnew-O);return tuple(row)
  train=[local(r) for r in train];held=[local(r) for r in held]
  field,_=base.load(a.far/mode/'far-completed.npz','cpu');D={k:v.detach().numpy() for k,v in field.items()}
  centers=np.array([-r[1][:3,:3].T@r[1][:3,3] for r in train]);dirs=np.array([r[1][2,:3] for r in train])
  @functools.lru_cache(maxsize=8)
  def get(i):
   row=train[i];path=out/('train-depth-'+row[-1]['photoId']+'.npz')
   rgb=np.asarray(Image.open(row[3]).convert('RGB'),np.float32)/255;mask=np.asarray(Image.open(row[4]).convert('L'),np.float32)/255;rgba=np.concatenate([rgb,mask[...,None]],-1)
   if path.exists():f=np.load(path);return f['depth'].astype(np.float32),f['sigma'].astype(np.float32),f['opacity'].astype(np.float32),rgba
   d,sigma,alpha=mod.raster_depth(D,row,S);np.savez_compressed(path,depth=d.astype(np.float16),sigma=sigma.astype(np.float16),opacity=alpha.astype(np.float16));return d,sigma,alpha,rgba
  reports=[]
  for row in held:
   name,V,K,*_=row;R=V[:3,:3];C=-R.T@V[:3,3];td,ts,ta=mod.raster_depth(D,row,S);cam=np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],-1);P=(cam*td[...,None])@R+C;preds=[];weights=[];used=[]
   # Adjacent sweep photos may be almost co-located yet face completely
   # different headings. Select overlapping orientations as well as proximity.
   score=(1-dirs@R[2])*15+np.linalg.norm(centers-C,axis=1)*.1
   for i in np.argsort(score)[:7]:
    q=train[i];d,sig,op,rgba=get(i);p0=P@q[1][:3,:3].T+q[1][:3,3];z=p0[...,2];uv=p0[...,:2]/np.maximum(z[...,None],1e-5)*[q[2][0,0],q[2][1,1]]+[q[2][0,2],q[2][1,2]]
    da=mod.remap(d,uv);sa=mod.remap(sig,uv);oa=mod.remap(op,uv);uv0=(uv+.5)*[rgba.shape[1]/S,rgba.shape[0]/S]-.5;col=mod.remap(rgba,uv0)
    tol=np.maximum(10,z*.022);agree=1-mod.smooth(abs(z-da),tol*.4,tol)
    uncertainty=(1-mod.smooth(sa,np.maximum(10,z*.03),np.maximum(22,z*.065)))*(1-mod.smooth(ts,np.maximum(10,td*.03),np.maximum(22,td*.065)))
    valid=(z>150)&(col[...,3]>.99)&(oa>.65)&(ta>.65)
    # Terrain near the camera is not included in this distant skyline field.
    w=valid*agree*uncertainty/(.5+np.linalg.norm(centers[i]-C)/12)
    preds.append(col[...,:3]);weights.append(w);used.append(q[-1]['photoId'])
   assert len(set(used))==len(used)
   A=np.stack(preds);Q=np.stack(weights);tot=np.zeros_like(Q)
   for i in range(len(Q)):
    for j in range(i+1,len(Q)):
     wt=np.minimum(Q[i],Q[j])*(1-mod.smooth(np.max(abs(A[i]-A[j]),axis=-1),.045,.15));tot[i]+=wt;tot[j]+=wt
   den=tot.sum(0);color=(A*tot[...,None]).sum(0)/np.maximum(den[...,None],1e-6);blend=mod.smooth(den,.1,.55)*mod.smooth(ta,.5,.9)
   with torch.no_grad():im,tr,_=base.render(field,row,S,'cpu','cpu',2)
   pred=im.numpy();t=tr.numpy();straight=np.clip((pred-t[...,None]*bg)/np.maximum(1-t[...,None],1e-6),0,1);refined=straight*(1-blend[...,None])+color*blend[...,None];recon=refined*(1-t[...,None])+t[...,None]*bg
   truth,mask=base.get_image(row,S,'cpu');truth=truth.numpy();valid=mask.numpy()&(ta>.65);changed=valid&(blend>.25)
   mae=lambda v,k:float(np.mean(abs(v-truth)[k])) if k.any() else None
   report={'photoId':row[-1]['photoId'],'staticCoveredPixels':int(valid.sum()),'refinementPixels':int(changed.sum()),'baselineMAE':mae(straight,valid),'refinedMAE':mae(refined,valid),'baselineRefinedRegionMAE':mae(straight,changed),'refinedRegionMAE':mae(refined,changed),'refinementFraction':float(changed.sum()/max(1,valid.sum())),'sources':used};reports.append(report);print(mode,report,flush=True)
   H=round(S*m['size'][1]/m['size'][0])
   for tag,arr in [('reference',truth),('base',pred),('refined',recon),('blend',np.repeat(blend[...,None],3,-1))]:Image.fromarray(np.uint8(np.clip(arr,0,1)*255+.5)).resize((S,H),Image.Resampling.LANCZOS).save(out/(row[-1]['photoId']+'-'+tag+'.jpg'),quality=93)
  agg={k:float(np.mean([r[k] for r in reports if r[k] is not None])) if any(r[k] is not None for r in reports) else None for k in ['baselineMAE','refinedMAE','baselineRefinedRegionMAE','refinedRegionMAE','refinementFraction']};(out/'metrics.json').write_text(json.dumps({'views':reports,'aggregate':agg,'limits':'Rigidly aligned local training photographs; fixed shared distant geometry; two distinct photos agree in depth and color. Photographs are from narrow local sweeps, so translated viewpoint validity remains unproven and coverage outside their visible sector is unobserved.'},indent=2));print(mode,agg,flush=True)
if __name__=='__main__':main()
