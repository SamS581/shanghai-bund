"""Fixed shared skyline geometry, separate DAY/NIGHT appearance estimated
from corrected training cameras. Unsupported points remain explicitly
inferred through robust global color transfer, measured-only variant saved.
"""
import argparse,importlib.util,json,warnings
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image
import train_photoreal_adaptive as base
from photoreal_ply import export_ply
import photoreal_depth_detail as mod
def main():
 p=argparse.ArgumentParser();p.add_argument('lighting',type=Path);p.add_argument('far',type=Path);p.add_argument('farManifest',type=Path);p.add_argument('out',type=Path);p.add_argument('--side',type=int,default=640);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);S=a.side;cv2.setNumThreads(1);torch.set_num_threads(4)
 field,_=base.load(a.far,'cpu');ref={k:v.detach().numpy() for k,v in field.items()};N=len(ref['means']);O=np.array(json.load(open(a.farManifest))['worldOriginM']);orig=np.clip(.5+ref['sh'][:,0]*.28209479177387814,0,1)
 def local(row):
  row=list(row);row[1]=row[1].copy();R=row[1][:3,:3];C=np.asarray(row[-1]['cameraWorldM']);row[1][:3,3]=-R@(C-O);return tuple(row)
 for mode in ['day','night']:
  root=a.lighting/mode;out=a.out/mode;out.mkdir(exist_ok=True);train,m=base.data(root,'train',S);held,_=base.data(root,'holdout',S);assert not {q[-1]['photoId'] for q in train}&{q[-1]['photoId'] for q in held}
  samples=np.full((len(train),N,3),np.nan,np.float32);validRecords=[]
  for i,row0 in enumerate(train):
   row=local(row0);d,sigma,alpha=mod.raster_depth(ref,row,S);name,V,K,impath,maskpath,v=row;pc=ref['means']@V[:3,:3].T+V[:3,3];x,y,z=pc.T;u=x/np.maximum(z,.1)*K[0,0]+K[0,2];w=y/np.maximum(z,.1)*K[1,1]+K[1,2]
   valid=(z>150)&(z<2048)&(u>4)&(u<S-5)&(w>4)&(w<S-5);ix=np.flatnonzero(valid);ifEmpty=len(ix)==0
   if ifEmpty:validRecords.append({'photoId':v['photoId'],'samples':0});continue
   xx=np.rint(u[ix]).astype(int);yy=np.rint(w[ix]).astype(int);interior=cv2.erode(np.uint8(alpha>.7),np.ones((7,7),np.uint8))>0
   mask=np.asarray(Image.open(maskpath).convert('L').resize((S,S),Image.Resampling.NEAREST))>128;mask=cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8))>0
   use=interior[yy,xx]&mask[yy,xx]&(abs(d[yy,xx]-z[ix])<np.maximum(12,z[ix]*.025))&(sigma[yy,xx]<np.maximum(22,z[ix]*.055));ix=ix[use]
   rgb=np.asarray(Image.open(impath).convert('RGB'),np.float32)/255;xx=(u[ix]+.5)*rgb.shape[1]/S-.5;yy=(w[ix]+.5)*rgb.shape[0]/S-.5
   if len(ix):
    # 1-D remap chunks (<32767 columns), because OpenCV uses short maps.
    for start in range(0,len(ix),20000):
     end=min(start+20000,len(ix));col=cv2.remap(rgb,xx[start:end].astype(np.float32)[:,None],yy[start:end].astype(np.float32)[:,None],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)[:,0];samples[i,ix[start:end]]=col
   rep={'photoId':v['photoId'],'samples':len(ix)};validRecords.append(rep);print(mode,rep,flush=True)
  count=np.isfinite(samples[...,0]).sum(0);med=np.zeros((N,3),np.float32);err=np.ones(N,np.float32)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   for start in range(0,N,30000):
    end=min(start+30000,N);a0=samples[:,start:end];med[start:end]=np.nanmedian(a0,axis=0);err[start:end]=np.nanmedian(np.nanmean(abs(a0-med[None,start:end]),axis=-1),axis=0)
  known=(count>=2)&np.isfinite(med).all(1)&(err<(.095 if mode=='day' else .14));assert known.sum()>100,(mode,known.sum())
  # Explicit fallback for unseen surface colors: robust affine fit from observed
  # points. This is an inferred day/night color appearance, not new photographs.
  A=np.column_stack([orig[known],np.ones(known.sum())]);B=med[known];w=np.ones(len(A))
  for _ in range(5):
   coeff=np.linalg.solve(A.T@(A*w[:,None])+np.eye(4)*.01,A.T@(B*w[:,None]));e=np.mean(abs(A@coeff-B),axis=-1);w=np.minimum(1,.07/np.maximum(e,1.e-5))
  predicted=np.clip(np.column_stack([orig,np.ones(N)])@coeff,0,1).astype(np.float32);predicted[known]=med[known]
  updated={k:v.copy() for k,v in ref.items()};updated['sh'][:]=0;updated['sh'][:,0]=(predicted-.5)/.28209479177387814;updated['step']=np.array(0);np.savez_compressed(out/'far-completed.npz',**updated);export_ply(out/'far-completed.npz',out/'far-completed.ply')
  np.savez_compressed(out/'far-observed-only.npz',**{k:v[known] for k,v in updated.items() if k!='step'},step=np.array(0));export_ply(out/'far-observed-only.npz',out/'far-observed-only.ply');np.save(out/'observed-mask.npy',known)
  trained=base.params({k:updated[k] for k in ref},'cpu');observed=base.params({k:updated[k][known] for k in ref},'cpu');res=[]
  for row0 in held:
   row=local(row0);target,mask=base.get_image(row,S,'cpu')
   with torch.no_grad():baseim,t0,_=base.render(field,row,S,'cpu','cpu',2);im,t1,_=base.render(trained,row,S,'cpu','cpu',2);obs,t2,_=base.render(observed,row,S,'cpu','cpu',2)
   bg=np.array([.42,.44,.47],np.float32);eligible=mask.numpy()&((1-t0.numpy())>.7);both=eligible&((1-t2.numpy())>.5)
   straight=lambda im,tr:np.clip((im.numpy()-tr.numpy()[...,None]*bg)/np.maximum(1-tr.numpy()[...,None],1.e-6),0,1)
   mae=lambda q,k:float(np.mean(abs(q-target.numpy())[k])) if k.any() else None
   rep={'photoId':row[-1]['photoId'],'supportedPixels':int(eligible.sum()),'observedSupportedPixels':int(both.sum()),'duskBaselineMAE':mae(straight(baseim,t0),eligible),'relitMAE':mae(straight(im,t1),eligible),'duskBaselineMeasuredRegionMAE':mae(straight(baseim,t0),both),'observedRelitRegionMAE':mae(straight(im,t1),both)};res.append(rep);print(mode,rep,flush=True)
   H=round(S*m['size'][1]/m['size'][0])
   for tag,arr in [('reference',target.numpy()),('dusk',baseim.numpy()),('relit',im.numpy()),('measured-only',obs.numpy())]:Image.fromarray(np.uint8(np.clip(arr,0,1)*255+.5)).resize((S,H),Image.Resampling.LANCZOS).save(out/(row[-1]['photoId']+'-'+tag+'.jpg'),quality=93)
  agg={k:float(np.mean([r[k] for r in res if r[k] is not None])) for k in ['duskBaselineMAE','relitMAE','duskBaselineMeasuredRegionMAE','observedRelitRegionMAE']}
  rep={'lighting':mode,'pointCount':N,'observedRecolored':int(known.sum()),'inferredRecolored':int((~known).sum()),'trainViews':len(train),'views':res,'aggregate':agg,'trainColorSupport':validRecords,'fallbackAffineRGB':coeff.tolist(),'limits':'Fixed dusk geometry; local day/night training capture colors sampled only when learned depth/visibility and >=2 cameras agree. Unsupported colors are a robust affine approximation, not measured. Static eligible masks plus learned opacity on wholly withheld views; entire skyline completeness and all-angle accuracy not guaranteed.'};(out/'report.json').write_text(json.dumps(rep,indent=2));print(mode,agg,known.sum(),flush=True)
if __name__=='__main__':main()
