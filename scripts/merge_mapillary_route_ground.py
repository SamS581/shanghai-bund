"""Merge independently fitted north and south ground atlases without
claiming missing pavement. Only directly supported colors are copied;
a short feather is applied where both source atlases observe the same area.
"""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('north_meta',type=Path);p.add_argument('north_image',type=Path);p.add_argument('south',type=Path);p.add_argument('out',type=Path);p.add_argument('--blend-z',nargs=2,type=float,default=[-34.,-24.]);p.add_argument('--texel',type=float,default=.055);a=p.parse_args()
n=json.load(open(a.north_meta));s=json.load(open(a.south/'ground.json'))
bounds=[min(n['boundsXZ'][0],s['boundsXZ'][0]),min(n['boundsXZ'][1],s['boundsXZ'][1]),max(n['boundsXZ'][2],s['boundsXZ'][2]),max(n['boundsXZ'][3],s['boundsXZ'][3])]
step=a.texel;assert step>0;X,Z=np.meshgrid(np.arange(bounds[0],bounds[2],step,dtype=np.float32),np.arange(bounds[1],bounds[3],step,dtype=np.float32))
assert max(X.shape)<=8192,'Ground atlas exceeds portable 8192 texel dimension; increase --texel'
def sample(meta,path):
 im=np.array(Image.open(path).convert('RGBA'));u=(X-meta['boundsXZ'][0])/meta['texelM'];v=(Z-meta['boundsXZ'][1])/meta['texelM']
 rgb=cv2.remap(im[...,:3],u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);valid=cv2.remap(im[...,3],u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>200
 return rgb,valid
A,av=sample(n,a.north_image);B,bv=sample(s,a.south/'ground.webp');both=av&bv;lo,hi=a.blend_z;assert hi>lo;w=np.clip((Z-lo)/(hi-lo),0,1);w=w*w*(3-2*w)
# Avoid blending misregistered detail: where RGB differs substantially,
# prefer the locally observed atlas nearest its own capture segment.
similar=np.max(np.abs(A.astype(np.int16)-B.astype(np.int16)),axis=-1)<42;w=np.where(similar,w,(w>.5).astype(np.float32));w=np.where(av&~bv,0,np.where(bv&~av,1,w))
rgb=np.uint8(np.clip(A*(1-w[...,None])+B*w[...,None],0,255));valid=av|bv;rgb[~valid]=0
a.out.mkdir(exist_ok=True,parents=True);Image.fromarray(np.dstack([rgb,valid.astype(np.uint8)*255])).save(a.out/'ground.webp',quality=92,method=4)
report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0; two mutually supported observed pavement atlases','planeYXZ':n['planeYXZ'],'southPlaneYXZ':s['planeYXZ'],'blendZ':a.blend_z,'boundsXZ':[bounds[0],bounds[1],float(bounds[0]+X.shape[1]*step),float(bounds[1]+X.shape[0]*step)],'texelM':step,'dimensions':[X.shape[1],X.shape[0]],'observedAreaM2':float(valid.sum()*step*step),'northObservedResampledM2':float(av.sum()*step*step),'southObservedResampledM2':float(bv.sum()*step*step),'sharedObservedAreaM2':float(both.sum()*step*step),'limits':'Blend only observed pavement; each new plane joins its predecessor with smooth interpolation. Unsupported regions remain transparent. Absolute datum not surveyed.'}
# Ordered smooth transitions preserve previously fitted plane bands.
bands=n.get('planeBands',[])
if not bands and 'southPlaneYXZ' in n:bands=[{'planeYXZ':n['southPlaneYXZ'],'blendZ':n['blendZ']}]
report['planeBands']=bands+[{'planeYXZ':s['planeYXZ'],'blendZ':a.blend_z}]
(a.out/'ground.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
