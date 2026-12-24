"""Full-route 2.5cm ground texture tiles from actual original panoramas.
Uses frozen camera roles, previously fitted blended planes, and only the older
observed footprint as a spatial support prior. RGB is independent of old atlas.
No holdout imagery contributes to any texture.
"""
import argparse,io,json,warnings,zipfile
from pathlib import Path
import numpy as np,cv2
from PIL import Image
def plane(x,z,g):
 a,b,c=g['planeYXZ'];y=a*x+b*z+c
 for band in g.get('planeBands',[]):
  a,b,c=band['planeYXZ'];l,h=band['blendZ'];t=np.clip((z-l)/(h-l),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def project(ray,w,h):
 r=np.linalg.norm(ray,axis=-1)
 return ((np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(ray[...,1]/np.maximum(r,1e-8),-1,1))/np.pi)*h-.5).astype(np.float32)
def main():
 p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('originals',type=Path);p.add_argument('plan',type=Path);p.add_argument('route',type=Path);p.add_argument('old_texture',type=Path);p.add_argument('out',type=Path);p.add_argument('--texel',type=float,default=.025);p.add_argument('--tiles',nargs='*');a=p.parse_args();cv2.setNumThreads(2);a.out.mkdir(exist_ok=True,parents=True)
 g=json.load(open(a.route))['ground'];plan=json.load(open(a.plan))['tiles'];old=np.asarray(Image.open(a.old_texture).convert('RGBA'));ox,oz,*_=g['boundsXZ'];ot=g['texelM'];tex=a.texel
 results=[]
 with zipfile.ZipFile(a.capture) as z:
  poses={q['id']:q for q in json.load(z.open('poses.json'))['poses']}
  for spec in plan:
   if a.tiles and spec['id'] not in a.tiles:continue
   z0,z1=spec['coreZ'];ids=[q['id'] for q in poses.values() if q['role']=='train' and z0-20<=q['cameraLocalM'][2]<=z1+20];assert not set(ids)&{q['id'] for q in poses.values() if q['role']=='holdout'}
   C=np.asarray([poses[id]['cameraLocalM'] for id in ids]);x0=np.floor((C[:,0].min()-14)/tex)*tex;x1=np.ceil((C[:,0].max()+14)/tex)*tex
   # Uniform global center samples; all tile boundaries share an index grid.
   z0=round(z0/tex)*tex;z1=round(z1/tex)*tex;nx=int(round((x1-x0)/tex));nz=int(round((z1-z0)/tex))
   xs=x0+(np.arange(nx,dtype=np.float32)+.5)*tex;zs=z0+(np.arange(nz,dtype=np.float32)+.5)*tex
   X,Z=np.meshgrid(xs,zs);P=np.stack([X,plane(X,Z,g),Z],-1).astype(np.float32)
   oldAlpha=cv2.remap(old[...,3],((X-ox)/ot-.5).astype(np.float32),((Z-oz)/ot-.5).astype(np.float32),cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>127
   # Prior limits possible water projection to the old actually observed ground footprint.
   W=np.zeros((nz,nx,4),np.float32);color=np.zeros((nz,nx,4,3),np.uint8)
   for id in ids:
    q=poses[id];c=np.asarray(q['cameraLocalM'],np.float32);rot=np.asarray(q['rotationCameraToWorld'],np.float32)
    cols=np.flatnonzero(abs(xs-c[0])<18);rows=np.flatnonzero(abs(zs-c[2])<18)
    if not len(cols) or not len(rows):continue
    r,col=rows[0],cols[0];wp=W[r:r+len(rows),col:col+len(cols)];cp=color[r:r+len(rows),col:col+len(cols)]
    patch=P[r:r+len(rows),col:col+len(cols)];v=patch-c;dist=np.linalg.norm(v,axis=-1);inc=np.maximum(0,-v[...,1]/np.maximum(dist,1e-6))
    direction=v@rot
    lab=np.asarray(Image.open(io.BytesIO(z.read('train/'+id+'-labels.png'))));lu,lv=project(direction,lab.shape[1],lab.shape[0])
    dynamic=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((5,5),np.uint8))
    label=cv2.remap(lab,lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dyn=cv2.remap(dynamic,lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
    valid=np.isin(label,[0,1])&(dyn==0)&(dist<19)&(inc>.065)&oldAlpha[r:r+len(rows),col:col+len(cols)]
    if not valid.any():continue
    with Image.open(a.originals/(id+'.jpg')) as im:im.load();assert im.size==(7680,3840);rgb=np.asarray(im.convert('RGB'))
    u,w=project(direction,rgb.shape[1],rgb.shape[0]);sample=cv2.remap(rgb,u,w,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
    score=np.where(valid,inc**2/(dist**2+1),0).astype(np.float32)
    slot=wp.argmin(-1);rr,cc=np.indices(slot.shape);use=score>wp[rr,cc,slot];i,j=rr[use],cc[use];k=slot[use];wp[i,j,k]=score[use];cp[i,j,k]=sample[use]
   rgba=np.zeros((nz,nx,4),np.uint8);support=np.zeros((nz,nx),np.uint8)
   for r in range(0,nz,128):
    ww=W[r:r+128];cc=color[r:r+128].astype(np.float32);valid=ww>0;cc[~valid]=np.nan
    with warnings.catch_warnings():
     warnings.simplefilter('ignore');med=np.nanmedian(cc,axis=2)
    agree=valid&(np.abs(cc-med[:,:,None,:]).mean(-1)<19);n=agree.sum(-1);wt=ww*agree;tot=wt.sum(-1);val=np.nansum(cc*wt[...,None],axis=2)/np.maximum(tot[...,None],1e-8)
    rgba[r:r+128,:,:3]=np.uint8(np.clip(val+.5,0,255));rgba[r:r+128,:,3]=np.uint8(n>=2)*255;support[r:r+128]=n
   filename=spec['id']+'.png';Image.fromarray(rgba).save(a.out/filename,compress_level=3)
   rep={'tile':spec['id'],'file':filename,'boundsXZ':[x0,z0,x1,z1],'dimensions':[nx,nz],'texelM':tex,'trainPanoramas':len(ids),'observedAreaM2':float(np.count_nonzero(rgba[...,3])*tex*tex),'threePlusAreaM2':float(np.count_nonzero(support>=3)*tex*tex),'oldObservedFootprintM2':float(np.count_nonzero(oldAlpha)*tex*tex)}
   results.append(rep);print(rep,flush=True)
   (a.out/'manifest.json').write_text(json.dumps({'source':g['source'],'planeYXZ':g['planeYXZ'],'planeBands':g['planeBands'],'tiles':results,'observedAreaM2':sum(r['observedAreaM2'] for r in results),'limits':'Observed ground prior, original 7680x3840 source, independently agreeing >=2 training photographs, no heldout colors. Fitted blended planes, not scan microrelief.'},indent=2))
if __name__=='__main__':main()
