"""Audit actual ground coverage using 1351 qualified metric candidate,
fixed modeled pavement elevation, original perspective source masks, no
reserve source appearance. Report cross-station support before texture fit."""
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/sfm-1349');o=p/'expanded-ground-1356';o.mkdir(exist_ok=True);J=json.load(open(p/'prior-bundle-poses-1351-private.json'));assert J['qualifiedMetricCandidate'];D=J['poses'];G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];E=np.asarray(json.load(open('quality-pilot-387/physical-walk-envelope-500.json'))['samples']);cv2.setNumThreads(2)
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3.-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
step=.04;x0,z0,x1,z1=6.,90.,38.,137.;X,Z=np.meshgrid(np.arange(x0+step/2,x1,step),np.arange(z0+step/2,z1,step));P=np.stack([X,gy(X,Z),Z],-1).astype('f4');H,W=X.shape
K=[];cols=[];rows=[];groups=[];names=list(D)
for name,q in D.items():
 im=cv2.imread(str(p/'images'/name));m=cv2.imread(str(p/'ground-masks-1356'/(name+'.png')),0);h,w=m.shape;assert (w,h)==(2016,1512)
 a=(P-np.asarray(q['C'],'f4'))@np.asarray(q['R'],'f4').T;depth=a[...,2];uv=a[...,:2]/np.maximum(depth[...,None],.05);r2=(uv*uv).sum(-1);fx,fy,cx,cy=np.asarray(q['Knormalized'])*[w,h,w,h];k1,k2=q['radial'];fac=1+k1*r2+k2*r2*r2;u=(fx*uv[...,0]*fac+cx-.5).astype('f4');v=(fy*uv[...,1]*fac+cy-.5).astype('f4')
 ma=cv2.remap(m,u,v,cv2.INTER_NEAREST)>0;col=cv2.remap(im,u,v,cv2.INTER_LINEAR)[...,::-1];duz,dux=np.gradient(u);dvz,dvx=np.gradient(v);tr=dux**2+duz**2+dvx**2+dvz**2;det=(dux*dvz-duz*dvx)**2;smin=np.sqrt(np.maximum((tr-np.sqrt(np.maximum(tr*tr-4*det,0)))/2,0))
 ok=ma&(depth>1.2)&(depth<20)&(smin>.25);ok=cv2.erode(ok.astype('u1'),np.ones((3,3),'u1'))>0;group=0 if q['C'][0]<19 else 1;groups.append(group);K.append(ok);cols.append(col);rows.append({'name':name,'group':group,'observedAreaM2':float(ok.sum()*step*step),'medianSourcePixelsPerTexel':float(np.median(smin[ok])) if ok.any() else None});print(rows[-1],flush=True)
np.savez_compressed(o/'coverage-1356-private.npz',masks=np.asarray(K),colors=np.asarray(cols),groups=groups,names=names,bounds=[x0,z0,x1,z1],step=step)
K=np.array(K);g=np.array(groups);a=K[g==0].sum(0);b=K[g==1].sum(0);span=(a>0)&(b>0);out=np.zeros((H,W,3),'u1');out[a>0]=[190,90,65];out[b>0]=[70,150,220];out[span]=[110,220,125];center=np.interp(Z,E[:,0],E[:,1]);lo=np.interp(Z,E[:,0],E[:,2])+center;hi=np.interp(Z,E[:,0],E[:,3])+center;en=(X>=lo)&(X<=hi);outline=en&~cv2.erode(en.astype('u1'),np.ones((3,3),'u1')).astype(bool);out[outline]=[250,250,250];im=Image.fromarray(out);im.thumbnail((600,750));im.save(o/'coverage-1356-private.jpg',quality=92)
rep={'rows':rows,'gridM':step,'totalObservedM2':float((a+b>0).sum()*step**2),'crossStationGeometricOverlapM2':float(span.sum()*step**2),'crossStationOverlapInsideWalkableM2':float((span&en).sum()*step**2),'twoOrMoreSourcesM2':float((a+b>=2).sum()*step**2),'limits':'Projected expanded manually masked static image masks onto existing modeled plane, before feature alignment or color consistency; these are candidate coverage, not verified ground texture.'};(o/'coverage-1356-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
