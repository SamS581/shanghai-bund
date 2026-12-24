"""Closed training-only longitudinal city stereo.
Forward motion supplies perspective scale changes as well as lateral parallax
from the curved path. Ambiguous near-epipole matches are rejected."""
import argparse,json,math,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import median_filter
W,H,F=768,512,650.
LEVELS=np.geomspace(50,1800,100).astype(np.float32)
X,Y=np.meshgrid((np.arange(W,dtype=np.float32)+.5-W/2)/F,(np.arange(H,dtype=np.float32)+.5-H/2)/F)
def basis(heading):
 h=np.deg2rad(heading);front=np.array([np.sin(h),.10,-np.cos(h)],np.float32);front/=np.linalg.norm(front);right=np.array([np.cos(h),0,np.sin(h)],np.float32);up=np.cross(right,front);M=np.stack([right,-up,front]);return M,front+X[...,None]*right-Y[...,None]*up
def project(q,w,h):
 norm=np.linalg.norm(q,axis=-1);return ((np.arctan2(q[...,0],-q[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(q[...,1]/np.maximum(norm,1e-8),-1,1))/np.pi)*h-.5).astype(np.float32)
def rectify(root,p,rays):
 rgb=np.asarray(Image.open(root/'train'/(p['id']+'-rgb.webp')).convert('RGB'));lab=np.asarray(Image.open(root/'train'/(p['id']+'-labels.png')))
 q=rays@np.asarray(p['rotationCameraToWorld'],np.float32);u,v=project(q,*rgb.shape[1::-1]);im=cv2.remap(rgb,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 u,v=project(q,*lab.shape[1::-1]);l=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dynamic=cv2.dilate(np.uint8((l>=11)&(l<=18)),np.ones((7,7),np.uint8))>0
 building=np.isin(l,[0,1,2,3,4,8,9])&~dynamic&(rays[...,1]>-.045)&(rays[...,1]<.12)
 gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype(np.float32)/255;mu=cv2.boxFilter(gray,-1,(11,11));std=np.sqrt(np.maximum(cv2.boxFilter(gray*gray,-1,(11,11))-mu*mu,.0001));norm=np.clip((gray-mu)/np.maximum(std,.025),-3,3)
 return im,gray,norm,std,building
def remap(im,u,v,mode=cv2.INTER_LINEAR):return cv2.remap(im,u,v,mode,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
def coords(C0,C1,d,M):
 delta=(C0-C1)@M.T;z=d+delta[2];zsafe=np.maximum(z,.01);u=((X*d+delta[0])/zsafe*F+W/2-.5).astype(np.float32);v=((Y*d+delta[1])/zsafe*F+H/2-.5).astype(np.float32);return u,v,z
def choose(C,i,M):
 delta=(C-C[i])@M.T;dist=np.linalg.norm(delta,axis=1)
 # Axial displacement and transverse baseline. Spread both directions if available.
 cand=[int(j) for j in np.argsort(abs(dist-58)) if 24<=dist[j]<=100 and j!=i];out=[]
 for sign in [-1,1]:
  for j in cand:
   if np.sign(delta[j,2])!=sign:continue
   if all(abs(C[j,2]-C[k,2])>13 for k in out):out.append(j)
   if sum(np.sign(delta[k,2])==sign for k in out)>=2:break
 for j in cand:
  if len(out)>=4:break
  if all(abs(C[j,2]-C[k,2])>13 for k in out):out.append(j)
 return out
def sweep(args):
 root,out,poses,i,heading=args;cv2.setNumThreads(1);M,rays=basis(heading);C=np.array([p['cameraLocalM'] for p in poses],np.float32);ref,rg,rn,rs,rb=rectify(root,poses[i],rays);js=choose(C,i,M);others=[rectify(root,poses[j],rays) for j in js]
 if len(js)<3:return
 build=cv2.dilate(rb.astype(np.uint8),np.ones((5,5),np.uint8))>0;costs=np.empty((len(LEVELS),H,W),np.float32);otherMasks=[cv2.dilate(b.astype(np.uint8),np.ones((5,5),np.uint8)) for _,_,_,_,b in others]
 for k,d in enumerate(LEVELS):
  err=[]
  for j,(_,g,n,s,b),bm in zip(js,others,otherMasks):
   u,v,z=coords(C[i],C[j],d,M);mask=(remap(bm,u,v,cv2.INTER_NEAREST)>0)&build&(z>8)
   raw=np.minimum(abs(remap(g,u,v)-rg),.4)*1.6+.32*np.minimum(abs(remap(n,u,v)-rn),2.5)
   cnt=cv2.boxFilter(mask.astype(np.float32),-1,(5,5));c=cv2.boxFilter(raw*mask,-1,(5,5))/np.maximum(cnt,.001);err.append(np.where(cnt>.75,c,3))
  es=np.sort(np.stack(err),axis=0);costs[k]=.38*es[0]+.47*es[1]+.15*es[2]
 ix=costs.argmin(0);best=np.take_along_axis(costs,ix[None],0)[0];second=np.min(np.where(abs(np.arange(len(LEVELS))[:,None,None]-ix)>3,costs,10),axis=0)
 prev=np.take_along_axis(costs,np.maximum(ix-1,0)[None],0)[0];nxt=np.take_along_axis(costs,np.minimum(ix+1,len(LEVELS)-1)[None],0)[0];sub=np.clip(.5*(prev-nxt)/np.maximum(prev-2*best+nxt,1e-6),-.65,.65);dep=(LEVELS[0]*np.power(LEVELS[1]/LEVELS[0],ix+sub)).astype(np.float32);smooth=median_filter(dep,size=3)
 # Reject low scale-parallax around the epipole, not simply nearby matches.
 spread=np.zeros((H,W),np.float32)
 for j in js:
  u,v,z=coords(C[i],C[j],dep,M);u2,v2,_=coords(C[i],C[j],dep*1.10,M);spread=np.maximum(spread,np.hypot(u-u2,v-v2))
 ok=rb&(ix>0)&(ix<len(LEVELS)-1)&(best<.35)&(second-best>.012)&(rs>.014)&(abs(dep-smooth)<.12*dep)&(spread>.45)
 np.savez_compressed(out/(poses[i]['id']+'-raw.npz'),depth=dep,valid=ok,rgb=ref,margin=second-best,best=best)
 print('sweep',heading,poses[i]['id'],int(rb.sum()),int(ok.sum()),flush=True)
 return i
def main():
 p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('out',type=Path);p.add_argument('--heading',type=int,required=True);p.add_argument('--references',type=int,default=12);p.add_argument('--jobs',type=int,default=3);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 poses=[q for q in json.load(open(a.capture/'poses.json'))['poses'] if q['role']=='train'];n=len(poses);ids=np.rint(np.linspace(0,n-1,a.references)).astype(int);jobs=[(a.capture,a.out,poses,i,a.heading) for i in ids if not (a.out/(poses[i]['id']+'-raw.npz')).exists()]
 with ProcessPoolExecutor(max_workers=a.jobs) as ex:list(ex.map(sweep,jobs))
 M,rays=basis(a.heading);C=np.array([q['cameraLocalM'] for q in poses],np.float32);raw={i:np.load(a.out/(poses[i]['id']+'-raw.npz')) for i in ids if (a.out/(poses[i]['id']+'-raw.npz')).exists()};P=[];RGB=[];S=[];CAM=[];rows=[]
 for i,q in raw.items():
  d=q['depth'];agree=np.zeros((H,W),np.uint8)
  for j,r in raw.items():
   if i==j or abs(C[i,2]-C[j,2])<18:continue
   u,v,z=coords(C[i],C[j],d,M);target=remap(r['depth'],u,v,cv2.INTER_NEAREST);valid=remap(r['valid'].astype(np.uint8),u,v,cv2.INTER_NEAREST)>0
   agree+=valid&(z>8)&(abs(target-z)<.075*z)
  valid=q['valid']&(agree>=1);_,lbl,st,_=cv2.connectedComponentsWithStats(valid.astype(np.uint8));valid=(lbl>0)&(st[lbl,cv2.CC_STAT_AREA]>=4);world=C[i]+rays*d[...,None]
  valid&=(world[...,1]>-5.2)&(world[...,1]<45)&(np.linalg.norm(world-C[i],axis=-1)>75)&(((world[...,2]<-225) if a.heading==0 else (world[...,2]>315))|(world[...,0]>180))
  P.append(world[valid]);RGB.append(q['rgb'][valid]);S.append(agree[valid]);CAM.append(np.full(valid.sum(),i,np.int16));np.savez_compressed(a.out/(poses[i]['id']+'-depth.npz'),world=world,valid=valid,rgb=q['rgb'],depth=d,agree=agree)
  rows.append({'id':poses[i]['id'],'crossSupportedPixels':int(valid.sum()),'multiReferencePixels':int((valid&(agree>=2)).sum())})
 xyz=np.concatenate(P);rgb=np.concatenate(RGB);sup=np.concatenate(S);cam=np.concatenate(CAM);np.savez_compressed(a.out/'points.npz',xyz=xyz,color=rgb,support=sup,camera=cam)
 report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0, 144 training cameras; all 28 whole-photo holdouts excluded','heading':a.heading,'staticClasses':'building, wall, fence, road, sidewalk, vegetation and terrain near horizon','referenceViews':rows,'resolution':[W,H],'depthRangeM':[50,1800],'crossSupportedSamples':len(xyz),'multiReferenceSamples':int((sup>=2).sum()),'limits':'Lower horizon stereo may measure some vegetation motion. Axial stereo has weak depth around epipoles; low parallax and ambiguous matches rejected.'};json.dump(report,open(a.out/'report.json','w'),indent=2);print(report,flush=True)
 fig=Image.new('RGB',(W*2,H*3+32),'white');draw=ImageDraw.Draw(fig);draw.text((8,8),f'Lower bank heading {a.heading}: actual source image / validated depth',fill='black')
 for k,i in enumerate(list(raw)[::max(1,len(raw)//3)][:3]):
  q=np.load(a.out/(poses[i]['id']+'-depth.npz'));d=q['depth'];v=q['valid'];c=cv2.applyColorMap(np.uint8(np.clip((np.log(d)-np.log(50))/np.log(1800/50)*255,0,255)),cv2.COLORMAP_TURBO)[...,::-1];c[~v]=26;fig.paste(Image.fromarray(q['rgb']),(0,32+k*H));fig.paste(Image.fromarray(c),(W,32+k*H))
 fig.save(a.out/'comparison.jpg',quality=90)
if __name__=='__main__':main()
