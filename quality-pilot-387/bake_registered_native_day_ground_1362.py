"""Candidate fixed native photograph-derived day pavement atlas.
Connect strong cross-station structure bridge to same-station SIFT
network and the qualified independent 2026 native ground anchor.
Resample 4032x3024 originals (not low-res orthos) onto a common 2cm grid.
Keep only two-station agreement, best-resolved actual source color.
No hole fill, reserve appearance or material selection."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/sfm-1349');o=p/'native-ground-atlas-1362';o.mkdir(exist_ok=True);cv2.setNumThreads(2)
T=json.load(open(p/'ground-register-1359/transforms-1359-private.json'))['matrix'];A=json.load(open(p/'ground-native-anchor-1361/anchor-1361-public.json'));B=json.load(open(p/'ground-cross-1360/cross-1360-public.json'));Q=json.load(open(p/'prior-bundle-poses-1351-private.json'))['poses'];D={q['name']:q for q in json.load(open(p/'input-1349-private.json'))}
def mat(A):return np.vstack([np.array(A),[0,0,1]])
anchor=next(q for q in A['rows'] if q['sourceI']=='wp/new-00.jpg' and q['qualifiedBridge']);bridge=next(q for q in B['rows'] if q['sourceI']=='wp/new-08.jpg' and q['sourceJ']=='wp/new-03.jpg' and q['qualifiedBridge']);assert bridge['reservedAfter']['groutCorr']>.75
base=mat(anchor['sourceIToJMatrix'])@np.linalg.inv(mat(T['wp/new-00.jpg']));W={k:base@mat(t) for k,t in T.items()};W['wp/new-08.jpg']=W['wp/new-03.jpg']@mat(bridge['sourceIToJMatrix'])
# Second independent B source if direct spatial-reserve color structure
# passed, but can contribute only where cross-station color corroborates.
b2=next(q for q in B['rows'] if q['sourceI']=='wp/old-02.jpg' and q['sourceJ']=='wp/new-13.jpg' and q['qualifiedBridge']);W['wp/new-13.jpg']=W['wp/old-02.jpg']@np.linalg.inv(mat(b2['sourceIToJMatrix']))
G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];E=np.asarray(json.load(open('quality-pilot-387/physical-walk-envelope-500.json'))['samples'])
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3.-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
# Use only source-native photos; no reserve file.
root=p.parent.parent
old={q['id']:root/'original-day-ground-1334'/q['filename'] for q in json.load(open(root/'original-day-ground-1334/manifest-private.json'))}
new={q['id']:p.parent/'promenade-original-1348'/q['file'] for q in json.load(open(p.parent/'promenade-original-1348/manifest-original-1348-private.json')) if q['role']=='train-candidate'}
# world 2cm candidate region; margin around known expanded ortho coverage.
step=.02;x0,z0,x1,z1=6.,90.,38.,137.;NX=int(round((x1-x0)/step));NZ=int(round((z1-z0)/step));X,Z=np.meshgrid(x0+(np.arange(NX)+.5)*step,z0+(np.arange(NZ)+.5)*step)
target=np.stack([(X-6.)/.04-.5,(Z-90.)/.04-.5],-1).astype('f4');cols=[];weights=[];groups=[];rows=[]
for k,w in W.items():
 q=Q[k];id=D[k]['id'];f=old[id] if id in old else new[id];im=cv2.imread(str(f));assert im is not None and im.shape[:2]==(3024,4032),(id,im.shape if im is not None else None);m=cv2.imread(str(p/'ground-masks-1356'/(k+'.png')),0);assert m.shape==(1512,2016);h,w0=im.shape[:2]
 inv=np.linalg.inv(w);P0=target@inv[:2,:2].T+inv[:2,2];xx=6.+(P0[...,0]+.5)*.04;zz=90.+(P0[...,1]+.5)*.04;P=np.stack([xx,gy(xx,zz),zz],-1).astype('f4');a=(P-np.asarray(q['C'],'f4'))@np.asarray(q['R'],'f4').T;depth=a[...,2];uv=a[...,:2]/np.maximum(depth[...,None],.05);r2=(uv*uv).sum(-1);fx,fy,cx,cy=np.asarray(q['Knormalized'])*[w0,h,w0,h];k1,k2=q['radial'];fac=1+k1*r2+k2*r2*r2;u=(fx*uv[...,0]*fac+cx-.5).astype('f4');v=(fy*uv[...,1]*fac+cy-.5).astype('f4');ma=cv2.remap(m,(u+.5)/2-.5,(v+.5)/2-.5,cv2.INTER_NEAREST)>0;col=cv2.remap(im,u,v,cv2.INTER_LINEAR)[...,::-1];duz,dux=np.gradient(u);dvz,dvx=np.gradient(v);tr=dux**2+duz**2+dvx**2+dvz**2;det=(dux*dvz-duz*dvx)**2;smin=np.sqrt(np.maximum((tr-np.sqrt(np.maximum(tr*tr-4*det,0)))/2,0))
 ok=ma&(depth>1.1)&(depth<22)&(smin>.35)&(col.max(-1)-col.min(-1)<45)&(col.mean(-1)>30)&(col.mean(-1)<205);ok=cv2.erode(ok.astype('u1'),np.ones((5,5),'u1'))>0;wgt=np.where(ok,np.minimum(smin,4),0).astype('f4');cols.append(col);weights.append(wgt);g=0 if q['C'][0]<19 else 1;groups.append(g);rows.append({'source':k,'group':g,'pixelsNativeMapped':int(ok.sum()),'medianSourceResolutionPer2cmTexel':float(np.median(smin[ok])) if ok.any() else None});print(rows[-1],flush=True)
# Color corroboration across station, best native resolution sample not
# averaging grout lines. Each pair has independent geometry registration.
chosen=np.zeros((NZ,NX,3),'u1');best=np.zeros((NZ,NX),'f4');pairCount=np.zeros((NZ,NX),'u1');errs=np.zeros((NZ,NX),'f4');g=np.asarray(groups)
for i in np.flatnonzero(g==0):
 for j in np.flatnonzero(g==1):
  a,b=cols[i],cols[j];wa,wb=weights[i],weights[j];dif=abs(a.astype('i2')-b.astype('i2')).mean(-1)/255;ok=(wa>0)&(wb>0)&(dif<.065);q=np.maximum(wa,wb)*np.clip(1-dif/.10,.35,1.);take=ok&(q>best);sel=np.where(wa[...,None]>=wb[...,None],a,b);chosen[take]=sel[take];best[take]=q[take];errs[take]=dif[take];pairCount+=ok
ok=best>0;en=(X>=np.interp(Z,E[:,0],E[:,1])+np.interp(Z,E[:,0],E[:,2]))&(X<=np.interp(Z,E[:,0],E[:,1])+np.interp(Z,E[:,0],E[:,3]));assert ok.any(),'No actual cross-station color support'
# Limit to support, feather only inward; no alpha outside observed area.
alpha=np.uint8(np.clip(cv2.distanceTransform(ok.astype('u1'),cv2.DIST_L2,3)/3,0,1)*255);chosen[~ok]=0;ys,xs=np.where(ok);xa=max(0,xs.min()-4);xb=min(NX,xs.max()+5);za=max(0,ys.min()-4);zb=min(NZ,ys.max()+5);im=np.dstack([chosen,alpha])[za:zb,xa:xb];Image.fromarray(im).save(o/'day-native-ground-atlas-1362-private.png');bounds=[x0+xa*step,z0+za*step,x0+xb*step,z0+zb*step]
pr=Image.fromarray(im,'RGBA');pr.thumbnail((700,700));canvas=Image.new('RGB',(740,740),'#222');canvas.paste(pr,(20,20),pr);dr=ImageDraw.Draw(canvas);dr.text((20,711),'Actual native source color only, cross-station overlap | no fill',fill='white');canvas.save(o/'atlas-1362-private.jpg',quality=95)
rep={'rows':rows,'gridM':step,'boundsXZ':bounds,'textureShape':[int(im.shape[0]),int(im.shape[1])],'crossStationCorroboratedAreaM2':float(ok.sum()*step*step),'crossStationInsideWalkableM2':float((ok&en).sum()*step*step),'multipleCompatiblePairsAreaM2':float((pairCount>=2).sum()*step*step),'medianCompatiblePairRGBCrossError':float(np.median(errs[ok])),'limits':'Original source radiance on modeled ground plane after independently constrained train-only structure registration. Native dusk anchor direct structure correspondence qualifies, not surveyed; separate whole-photo appearance and actual walking render still required. No source reserve colors or fill.'};(o/'atlas-1362-public.json').write_text(json.dumps(rep,indent=2));(o/'transforms-1362-private.json').write_text(json.dumps({k:v.tolist() for k,v in W.items()},indent=2));print(rep,flush=True)
