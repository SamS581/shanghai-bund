"""Source-photo-derived 8mm close-pavement ribbon. The old 2.5cm atlas
remains fallback. Two distinct high-incidence training panoramas must agree;
choose sharpest agreeing original sample, not a blurred average. Evaluate
independent whole-photo holdouts at actual downward camera viewpoints."""
import argparse,io,json,zipfile,math,warnings
from pathlib import Path
import cv2,numpy as np
from PIL import Image
def pano(ray,w,h):
 n=np.linalg.norm(ray,axis=-1);return ((np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(ray[...,1]/np.maximum(n,1e-7),-1,1))/np.pi)*h-.5).astype(np.float32)
def main():
 p=argparse.ArgumentParser();p.add_argument('originals',type=Path);p.add_argument('capture',type=Path);p.add_argument('plan',type=Path);p.add_argument('scene',type=Path);p.add_argument('out',type=Path);p.add_argument('--tile',required=True);p.add_argument('--texel',type=float,default=.008);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(1)
 plan=json.load(open(a.plan));tile=next(t for t in plan['tiles'] if t['id']==a.tile);train=set(tile['trainIds']);held=set(tile['holdoutIds']);assert not train&held
 m=json.load(open(a.scene/'scene-manifest.json'));g=m['pavement'];path=np.array(m['splat']['routePointsM']);T=a.texel;lo,hi=tile['coreZ'];q=np.linspace(lo,hi,1000);center=np.interp(q,path[:,2],path[:,0]);xmin=math.floor((center.min()-2.8)/T)*T;xmax=math.ceil((center.max()+2.8)/T)*T;zmin=lo;zmax=hi;W=int(math.ceil((xmax-xmin)/T));H=int(math.ceil((zmax-zmin)/T));xmax=xmin+W*T;zmax=zmin+H*T
 xs=xmin+(np.arange(W,dtype=np.float32)+.5)*T;zs=zmin+(np.arange(H,dtype=np.float32)+.5)*T
 def terrain(x,z):
  A,B,C=g['planeYXZ'];y=A*x+B*z+C
  for b in g.get('planeBands',[]):
   A,B,C=b['planeYXZ'];l,h=b['blendZ'];t=np.clip((z-l)/(h-l),0,1);t=t*t*(3-2*t);y=(1-t)*y+t*(A*x+B*z+C)
  return y
 # Three best distinct original cameras; rgba output keeps unobserved holes.
 qual=np.zeros((H,W,3),np.float16);col=np.zeros((H,W,3,3),np.uint8)
 with zipfile.ZipFile(a.capture) as z:
  rows={q['id']:q for q in json.load(z.open('poses.json'))['poses']};assert all(rows[id]['role']=='train' for id in train)
  for id in train:
   q=rows[id];C=np.array(q['cameraLocalM'],np.float32);Q=np.array(q['rotationCameraToWorld'],np.float32);ix=np.flatnonzero(abs(xs-C[0])<9);iz=np.flatnonzero(abs(zs-C[2])<9)
   if not len(ix) or not len(iz):continue
   with Image.open(a.originals/(id+'.jpg')) as im:rgb=np.asarray(im.convert('RGB'));assert rgb.shape[:2]==(3840,7680)
   labels=np.asarray(Image.open(io.BytesIO(z.read('train/'+id+'-labels.png'))));good=cv2.erode(np.uint8(np.isin(labels,[0,1])),np.ones((3,3),np.uint8))
   total=0
   for j0 in range(0,len(iz),160):
    jj=iz[j0:j0+160];xx,zz=np.meshgrid(xs[ix],zs[jj]);P=np.stack([xx,terrain(xx,zz),zz],-1);v=(P-C).astype(np.float32);dist=np.linalg.norm(v,axis=-1);inc=-v[...,1]/np.maximum(dist,1e-6);u,w=pano(v@Q,labels.shape[1],labels.shape[0]);ok=(cv2.remap(good,u,w,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0)&(inc>.38)&(dist<9)&(abs(xx-np.interp(zz,path[:,2],path[:,0]))<2.65)
    if not ok.any():continue
    ux,uy=pano(v@Q,rgb.shape[1],rgb.shape[0]);sample=cv2.remap(rgb,ux,uy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);score=np.where(ok,inc**2/(dist**2+1),0).astype(np.float32)
    sl=qual[jj[0]:jj[-1]+1,ix[0]:ix[-1]+1];cl=col[jj[0]:jj[-1]+1,ix[0]:ix[-1]+1];slot=sl.argmin(-1);rr,cc=np.indices(score.shape);use=score>sl[rr,cc,slot];ri,ci=rr[use],cc[use];kk=slot[use];sl[ri,ci,kk]=score[use];cl[ri,ci,kk]=sample[use];total+=int(use.sum())
   print(id,total,flush=True)
 rgba=np.zeros((H,W,4),np.uint8);n2=0;n3=0
 for y in range(0,H,96):
  c=col[y:y+96].astype(np.float32);q=qual[y:y+96].astype(np.float32);valid=q>0;c[~valid]=np.nan
  with warnings.catch_warnings():
   warnings.simplefilter('ignore');med=np.nanmedian(c,axis=2)
  agree=valid&(np.nan_to_num(abs(c-med[:,:,None,:]).mean(-1),nan=999)<20);n=agree.sum(-1);w=q*agree;slot=w.argmax(-1);rr,cc=np.indices(n.shape);value=c[rr,cc,slot];rgba[y:y+96,:,:3]=np.uint8(np.nan_to_num(value,nan=0));rgba[y:y+96,:,3]=np.uint8(n>=2)*255;n2+=int((n>=2).sum());n3+=int((n>=3).sum())
 file='ribbon-'+tile['id']+'.png';Image.fromarray(rgba,'RGBA').save(a.out/file,compress_level=4)
 baseTile=next(q for q in g['tiles'] if q['tile']==tile['id']);base=np.asarray(Image.open(a.scene/baseTile['file']).convert('RGBA'));bx0,bz0,bx1,bz1=baseTile['boundsXZ']
 # Compare only identical, mutually observed texels projected to each
 # actual down-looking wholly heldout panorama. Same calibrated plane.
 S=1024;f=S/2/np.tan(np.deg2rad(44));yy,xx=np.meshgrid((np.arange(S,dtype=np.float32)+.5-S/2)/f,(np.arange(S,dtype=np.float32)+.5-S/2)/f,indexing='ij');res=[]
 for id in held:
  q=rows[id];assert q['role']=='holdout';C=np.array(q['cameraLocalM'],np.float32);Q=np.array(q['rotationCameraToWorld'],np.float32)
  with Image.open(a.originals/(id+'.jpg')) as im:rgb=np.asarray(im.convert('RGB'))
  with zipfile.ZipFile(a.capture) as z:labels=np.asarray(Image.open(io.BytesIO(z.read('holdout/'+id+'-labels.png'))))
  for heading in [0,90,180,270]:
   hd,pt=np.deg2rad([heading,-55]);front=np.array([np.cos(pt)*np.sin(hd),np.sin(pt),-np.cos(pt)*np.cos(hd)],np.float32);right=np.array([np.cos(hd),0,np.sin(hd)],np.float32);up=np.cross(right,front);ray=front+xx[...,None]*right+yy[...,None]*(-up)
   den=ray[...,1];lam=(terrain(C[0],C[2])-C[1])/np.where(abs(den)>1e-6,den,-1e-6)
   for _ in range(4):
    P=C+ray*lam[...,None];lam=(terrain(P[...,0],P[...,2])-C[1])/np.where(abs(den)>1e-6,den,-1e-6)
   P=C+ray*lam[...,None];u=((P[...,0]-xmin)/T-.5).astype(np.float32);v=((P[...,2]-zmin)/T-.5).astype(np.float32);fine=cv2.remap(rgba,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
   u=((P[...,0]-bx0)/(bx1-bx0)*base.shape[1]-.5).astype(np.float32);v=((P[...,2]-bz0)/(bz1-bz0)*base.shape[0]-.5).astype(np.float32);old=cv2.remap(base,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
   u,v=pano(ray@Q,labels.shape[1],labels.shape[0]);lab=cv2.remap(labels,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);u,v=pano(ray@Q,rgb.shape[1],rgb.shape[0]);actual=cv2.remap(rgb,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
   valid=np.isin(lab,[0,1])&(lam>0)&(fine[...,3]>250)&(old[...,3]>250)
   if valid.sum()<1000:continue
   mae=lambda q:float(np.mean(abs(q[...,:3].astype(np.float32)-actual)[valid])/255)
   # High-frequency error separately, avoiding an appearance-only sharpness claim.
   gt=cv2.cvtColor(actual,cv2.COLOR_RGB2GRAY).astype(np.float32)/255;ga=lambda x:x-cv2.GaussianBlur(x,(0,0),2.)
   hf=lambda q:float(np.mean(abs(ga(cv2.cvtColor(q[...,:3],cv2.COLOR_RGB2GRAY).astype(np.float32)/255)-ga(gt))[valid]))
   rr={'photoId':id,'heading':heading,'supported':int(valid.sum()),'oldMAE':mae(old),'fineMAE':mae(fine),'oldHighFrequencyMAE':hf(old),'fineHighFrequencyMAE':hf(fine)};res.append(rr);print(rr,flush=True)
   for tag,ar in [('target',actual),('old',old[...,:3]),('fine',fine[...,:3])]:Image.fromarray(np.where(valid[...,None],ar,115).astype(np.uint8)).save(a.out/(id+'-'+str(heading)+'-'+tag+'.jpg'),quality=94)
 agg={k:float(np.average([r[k] for r in res],weights=[r['supported'] for r in res])) for k in ['oldMAE','fineMAE','oldHighFrequencyMAE','fineHighFrequencyMAE']} if res else {}
 rep={'tile':tile['id'],'file':file,'boundsXZ':[xmin,zmin,xmax,zmax],'dimensions':[W,H],'texelM':T,'observedAreaM2':n2*T*T,'threePlusAreaM2':n3*T*T,'views':res,'aggregate':agg,'limits':'Original training-only high incidence photo ribbon. Fitted plane, not relief; two agreeing source photos required. Old coarse atlas fallback, independent calibration holdouts used only for scoring.'};(a.out/'report.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k!='views'},flush=True)
if __name__=='__main__':main()
