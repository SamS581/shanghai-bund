"""Photographic near detail refinement on novel learned geometry.
Use distinct training PANORAMAS (not multiple crops of one photo) for
agreement. Tight metric depth/uncertainty limits suppress foreground tearing.
Evaluation uses only frozen heldout static alpha regions.
"""
import argparse,functools,importlib.util,json
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image
import train_photoreal_adaptive as base
import photoreal_depth_detail as mod
def smooth(v,l,h):
 t=np.clip((v-l)/(h-l),0,1);return t*t*(3-2*t)
def remap(a,uv):return cv2.remap(a,uv[...,0].astype(np.float32),uv[...,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('model',type=Path);p.add_argument('out',type=Path);p.add_argument('--side',type=int,default=768);p.add_argument('--neighbors',type=int,default=5);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);S=a.side;cv2.setNumThreads(1);torch.set_num_threads(4)
 train,m=base.data(a.dataset,'train',S);held,_=base.data(a.dataset,'holdout',S);assert not {q[-1]['photoId'] for q in train}&{q[-1]['photoId'] for q in held};field,_=base.load(a.model,'cpu');D={k:v.detach().numpy() for k,v in field.items()};bg=np.array([.42,.44,.47],np.float32)
 groups={}
 for i,row in enumerate(train):groups.setdefault(row[-1]['photoId'],[]).append(i)
 ids=list(groups);centers=np.array([-train[groups[id][0]][1][:3,:3].T@train[groups[id][0]][1][:3,3] for id in ids])
 @functools.lru_cache(maxsize=8)
 def acquire(i):
  row=train[i];name=row[0];path=a.out/('train-depth-'+Path(name).stem+'.npz')
  if path.exists():
   d=np.load(path);dep,sigma,alpha=d['depth'].astype(np.float32),d['sigma'].astype(np.float32),d['opacity'].astype(np.float32)
  else:
   dep,sigma,alpha=mod.raster_depth(D,row,S);np.savez_compressed(path,depth=dep.astype(np.float16),sigma=sigma.astype(np.float16),opacity=alpha.astype(np.float16));print('training depth',name,flush=True)
  rgba=np.asarray(Image.open(row[3]).convert('RGBA'),np.float32)/255
  return dep,sigma,alpha,rgba
 res=[]
 for row in held:
  name,V,K,*_=row;R=V[:3,:3];C=-R.T@V[:3,3];d,sigma,opacity=mod.raster_depth(D,row,S)
  yy,xx=np.meshgrid(np.arange(S,dtype=np.float32),np.arange(S,dtype=np.float32),indexing='ij');cam=np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],-1);P=(cam*d[...,None])@R+C
  preds=[];weights=[];used=[]
  for gi in np.argsort(np.linalg.norm(centers-C,axis=1))[:a.neighbors]:
   # Select one crop around the target direction from a distinct source panorama.
   ii=max(groups[ids[gi]],key=lambda i:np.dot(train[i][1][2,:3],R[2]));q=train[ii];dep,var,alpha,rgba=acquire(ii);p0=P@q[1][:3,:3].T+q[1][:3,3];z=p0[...,2];uv=p0[...,:2]/np.maximum(z[...,None],1e-5)*[q[2][0,0],q[2][1,1]]+[q[2][0,2],q[2][1,2]]
   da=remap(dep,uv);sa=remap(var,uv);oa=remap(alpha,uv);uv0=(uv+.5)*[rgba.shape[1]/S,rgba.shape[0]/S]-.5;col=remap(rgba,uv0)
   tol=np.maximum(.12,z*.03);agree=1-smooth(abs(z-da),tol*.35,tol)
   reliable=(1-smooth(sa,np.maximum(.10,z*.025),np.maximum(.24,z*.065)))*(1-smooth(sigma,np.maximum(.10,d*.025),np.maximum(.24,d*.065)))
   valid=(z>.4)&(z<155)&(col[...,3]>.99)&(oa>.6)&(opacity>.6)
   w=valid*agree*reliable/(.7+np.linalg.norm(centers[gi]-C)/4)
   preds.append(col[...,:3]);weights.append(w);used.append(ids[gi])
  assert len(set(used))==len(used)
  A=np.stack(preds);W=np.stack(weights);tot=np.zeros_like(W)
  for i in range(len(W)):
   for j in range(i+1,len(W)):
    wt=np.minimum(W[i],W[j])*(1-smooth(np.max(abs(A[i]-A[j]),axis=-1),.045,.15));tot[i]+=wt;tot[j]+=wt
  den=tot.sum(0);rgb=(A*tot[...,None]).sum(0)/np.maximum(den[...,None],1e-6);blend=smooth(den,.06,.35)*smooth(opacity,.5,.90)
  with torch.no_grad():im,tr,_=base.render(field,row,S,'cpu','cpu',2)
  pred=im.numpy();t=tr.numpy();straight=np.clip((pred-t[...,None]*bg)/np.maximum(1-t[...,None],1e-6),0,1);refined=straight*(1-blend[...,None])+rgb*blend[...,None];out=refined*(1-t[...,None])+t[...,None]*bg
  truth=np.asarray(Image.open(row[3]).convert('RGBA').resize((S,S),Image.Resampling.BOX),np.float32)/255;valid=truth[...,3]>.99;coverage=valid&(opacity>.5);changed=coverage&(blend>.25)
  mae=lambda a,k:float(np.mean(abs(a-truth[...,:3])[k])) if k.any() else None
  rep={'name':name,'heldoutPhotoId':row[-1]['photoId'],'eligiblePixels':int(coverage.sum()),'refinementPixels':int(changed.sum()),'baselineMAE':mae(straight,coverage),'refinedMAE':mae(refined,coverage),'baselineRefinedRegionMAE':mae(straight,changed),'refinedRegionMAE':mae(refined,changed),'refinementFraction':float(changed.sum()/max(1,coverage.sum())),'sourcePhotoIds':used};res.append(rep);print(rep,flush=True)
  for tag,arr in [('target',truth[...,:3]*truth[...,3,None]+bg*(1-truth[...,3,None])),('base',pred),('refined',out),('blend',np.repeat(blend[...,None],3,-1))]:Image.fromarray(np.uint8(np.clip(arr,0,1)*255+.5)).save(a.out/(Path(name).stem+'-'+tag+'.jpg'),quality=93)
 agg={k:float(np.mean([r[k] for r in res if r[k] is not None])) for k in ['baselineMAE','refinedMAE','baselineRefinedRegionMAE','refinedRegionMAE','refinementFraction']};(a.out/'metrics.json').write_text(json.dumps({'views':res,'aggregate':agg,'limits':'Near trained expected depth; two distinct actual training panoramas must agree. Geometry-conditioned heldout static alpha target does not prove full scene fidelity.'},indent=2));print(agg,flush=True)
if __name__=='__main__':main()
