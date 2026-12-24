"""Recover wider daytime skyline appearance using owner-authorized calibrated
2025 photographs. The center photo is withheld from color sampling; prior
camera/feature calibration used all five images. Keep private pixels local."""
import argparse,ast,json,warnings
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image
from photoreal_ply import export_ply
import train_photoreal_adaptive as base
import photoreal_depth_detail as mod

def main():
 p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('calibration',type=Path);p.add_argument('manualMasksScript',type=Path);p.add_argument('far',type=Path);p.add_argument('farManifest',type=Path);p.add_argument('out',type=Path);p.add_argument('--side',type=int,default=768);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);S=a.side;cv2.setNumThreads(1);torch.set_num_threads(4)
 O=np.asarray(json.load(open(a.farManifest))['worldOriginM']);views=json.load(open(a.calibration))['views'];polys=excludes=None
 for n in ast.parse(a.manualMasksScript.read_text()).body:
  if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name):
   if n.targets[0].id=='polys':polys=ast.literal_eval(n.value)
   if n.targets[0].id=='excludes':excludes=ast.literal_eval(n.value)
 assert polys and excludes is not None
 f,_=base.load(a.far,'cpu');D={k:v.detach().numpy() for k,v in f.items()};N=len(D['means'])
 train=[];hold=[];observed=[]
 for i,v in enumerate(views):
  # Original lens model was fitted independently for each camera. Undistort
  # before sampling and retain native detail rather than scaling to 800px.
  im=cv2.imread(str(next((a.prepared/'images').rglob(v['name']+'.jpg'))));h,w=im.shape[:2];assert abs(w/h-4/3)<.02
  W,H=1536,1152;im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA);fx=v['focalPixels']*W/800;fy=v['focalPixels']*H/600;K0=np.array([[fx,0,W/2],[0,fy,H/2],[0,0,1.]],np.float32);mapx,mapy=cv2.initUndistortRectifyMap(K0,np.array([v['radial'],0,0,0]),None,K0,(W,H),cv2.CV_32FC1);im=cv2.remap(im,mapx,mapy,cv2.INTER_LINEAR)
  mask=np.zeros((H,W),np.uint8);cv2.fillPoly(mask,[np.rint(np.array(polys[i])*[W/800,H/600]).astype(np.int32)],255)
  for x0,y0,x1,y1 in excludes[i]:cv2.rectangle(mask,(round(x0*W/800),round(y0*H/600)),(round(x1*W/800),round(y1*H/600)),0,-1)
  mask=cv2.remap(mask,mapx,mapy,cv2.INTER_NEAREST)
  row=[v['name'],np.eye(4,dtype=np.float32),np.array([[fx*S/W,0,(W/2+.5)*S/W-.5],[0,fy*S/H,(H/2+.5)*S/H-.5],[0,0,1.]],np.float32),None,None,dict(photoId=v['name'])];R=np.array(v['worldToCamera'],np.float32);C=np.array(v['cameraLocalM'])-O;row[1][:3,:3]=R;row[1][:3,3]=-R@C
  rgba=np.dstack([cv2.cvtColor(im,cv2.COLOR_BGR2RGB),mask]).astype(np.float32)/255
  (hold if v['name']=='IMG_4272' else train).append((tuple(row),rgba))
 assert len(train)==4 and len(hold)==1
 samples=np.full((len(train),N,3),np.nan,np.float32)
 for i,(row,rgba) in enumerate(train):
  d,sigma,alpha=mod.raster_depth(D,row,S);name,V,K,*_=row;pc=D['means']@V[:3,:3].T+V[:3,3];x,y,z=pc.T;u=x/np.maximum(z,.1)*K[0,0]+K[0,2];v=y/np.maximum(z,.1)*K[1,1]+K[1,2]
  ix=np.flatnonzero((z>150)&(z<2400)&(u>4)&(u<S-5)&(v>4)&(v<S-5));xx=np.rint(u[ix]).astype(int);yy=np.rint(v[ix]).astype(int)
  valid=(alpha[yy,xx]>.65)&(abs(d[yy,xx]-z[ix])<np.maximum(10,z[ix]*.025))&(sigma[yy,xx]<np.maximum(22,z[ix]*.065));ix=ix[valid];uvx=(u[ix]+.5)*rgba.shape[1]/S-.5;uvy=(v[ix]+.5)*rgba.shape[0]/S-.5;count=0
  for start in range(0,len(ix),20000):
   end=min(start+20000,len(ix));col=cv2.remap(rgba,uvx[start:end,None].astype(np.float32),uvy[start:end,None].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)[:,0];ok=col[:,3]>.99;samples[i,ix[start:end][ok]]=col[ok,:3];count+=int(ok.sum())
  observed.append({'sourceOrdinal':i,'supportedPointColors':count});print('owner training',i,count,flush=True)
 count=np.isfinite(samples[...,0]).sum(0);color=np.zeros((N,3),np.float32);err=np.ones(N,np.float32)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  for j in range(0,N,20000):
   q=samples[:,j:j+20000];md=np.nanmedian(q,axis=0);color[j:j+len(md)]=md;err[j:j+len(md)]=np.nanmedian(np.mean(abs(q-md[None]),axis=-1),axis=0)
 known=(count>=2)&np.isfinite(color).all(1)&(err<.10);updated={k:v.copy() for k,v in D.items()};updated['sh'][known]=0;updated['sh'][known,0]=(color[known]-.5)/.28209479177387814
 np.savez_compressed(a.out/'owner-day-completed.npz',**updated,step=np.array(0));export_ply(a.out/'owner-day-completed.npz',a.out/'owner-day-completed.ply')
 candidate=base.params(updated,'cpu');row,rgba=hold[0];target=cv2.resize(rgba[...,:3],(S,S),interpolation=cv2.INTER_AREA);mask=cv2.resize(rgba[...,3],(S,S),interpolation=cv2.INTER_AREA)>.99;bg=np.array([.42,.44,.47],np.float32);res={}
 for name,model in [('baseline',f),('candidate',candidate)]:
  with torch.no_grad():im,tr,_=base.render(model,row,S,'cpu','cpu',2)
  pred=im.numpy();trans=tr.numpy();valid=mask&((1-trans)>.65);straight=np.clip((pred-trans[...,None]*bg)/np.maximum(1-trans[...,None],1e-6),0,1);res[name]={'supportedPixels':int(valid.sum()),'colorMAE':float(np.mean(abs(straight-target)[valid])) if valid.any() else None}
  Image.fromarray(np.uint8(np.clip(pred,0,1)*255+.5)).resize((S,int(S*.75)),Image.Resampling.LANCZOS).save(a.out/(name+'.jpg'),quality=94)
 Image.fromarray(np.uint8(target*255+.5)).resize((S,int(S*.75)),Image.Resampling.LANCZOS).save(a.out/'private-reference.jpg',quality=94)
 report={'pointCount':N,'trainingPhotoCount':len(train),'colorHoldoutCount':len(hold),'directlyObservedAdditionalPointColors':int(known.sum()),'sourceCoverage':observed,'colorHoldout':res,'limits':'Four owner-authorized photographs used for colors; one color holdout from prior five-photo geometric calibration, not independently withheld for camera poses. Approximate GPS and camera height, previously estimated radial calibration. Raw photos and recovered photo-derived assets remain in private Library.'};(a.out/'report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=='__main__':main()
