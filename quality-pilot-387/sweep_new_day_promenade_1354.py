"""Unrectified metric candidate plane sweep after conventional stereo
rectification failed on the rotated camera network. Directly project rays
at hypothesized camera-z depths, use local normalized cross-correlation
over independent original TRAIN images, margin test and reciprocal depth
agreement between two reference cameras. No appearance reserves used."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/sfm-1349');o=p/'sweep-1354';o.mkdir(exist_ok=True);J=json.load(open(p/'prior-bundle-poses-1351-private.json'));assert J['qualifiedMetricCandidate'];Q=J['poses'];cv2.setNumThreads(2)
W,H=768,576;D={}
for k,x in Q.items():
 im=cv2.imread(str(p/'images'/k));assert im is not None;im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA);ma=cv2.imread(str(p/'masks'/(k+'.png')),0);ma=cv2.resize(ma,(W,H),interpolation=cv2.INTER_NEAREST)>0
 fx,fy,cx,cy=np.asarray(x['Knormalized'])*[W,H,W,H];k1,k2=x['radial'];gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f4')/255
 D[k]={'C':np.asarray(x['C'],'f4'),'R':np.asarray(x['R'],'f4'),'K':[fx,fy,cx,cy,k1,k2],'im':im,'gray':gray,'mask':ma}
Y,X=np.mgrid[:H,:W].astype('f4')
def rays(A):
 fx,fy,cx,cy,k1,k2=A['K'];uv=np.stack([(X-cx)/fx,(Y-cy)/fy],-1);a=uv.copy()
 for _ in range(5):
  r2=(a*a).sum(-1);a=uv/(1+k1*r2[...,None]+k2*r2[...,None]**2)
 return np.concatenate([a,np.ones((H,W,1),'f4')],-1)@A['R']
def project(B,P):
 q=(P-B['C'])@B['R'].T;z=q[...,2];fx,fy,cx,cy,k1,k2=B['K'];u=q[...,:2]/np.maximum(z[...,None],.01);r2=(u*u).sum(-1);fac=1+k1*r2+k2*r2*r2
 return (fx*u[...,0]*fac+cx).astype('f4'),(fy*u[...,1]*fac+cy).astype('f4'),z
def avg(x):return cv2.boxFilter(x,-1,(7,7),normalize=True)
dep=np.r_[1/np.linspace(1/4,1/120,106),np.geomspace(125,1000,36)].astype('f4')
spec=[('wp/old-00.jpg',['wp/old-05.jpg','wp/new-13.jpg','wp/old-04.jpg']),('wp/old-05.jpg',['wp/old-00.jpg','wp/new-00.jpg','wp/old-01.jpg']),('wp/old-01.jpg',['wp/old-03.jpg','wp/old-04.jpg','wp/old-05.jpg']),('wp/old-03.jpg',['wp/old-01.jpg','wp/old-02.jpg','wp/new-00.jpg'])]
rows=[];out={};proof=Image.new('RGB',(1024,2*430),'#222');dr=ImageDraw.Draw(proof)
for t,(a,bs) in enumerate(spec):
 A=D[a];ray=rays(A);gray=A['gray'];mu=avg(gray);sig=np.maximum(avg(gray*gray)-mu*mu,0);mask=cv2.erode(A['mask'].astype('u1'),np.ones((7,7),'u1'))>0;volume=np.empty((len(dep),H,W),'f2')
 for z,d in enumerate(dep):
  P=A['C']+ray*d;scores=[]
  for b in bs:
   B=D[b];u,v,Z=project(B,P);g=cv2.remap(B['gray'],u,v,cv2.INTER_LINEAR);ma=cv2.remap(B['mask'].astype('u1'),u,v,cv2.INTER_NEAREST)>0;mb=avg(g);var=np.maximum(avg(g*g)-mb*mb,0);cov=avg(gray*g)-mu*mb;cor=cov/np.sqrt(np.maximum(sig*var,1e-8));valid=(Z>1)&(u>4)&(u<W-5)&(v>4)&(v<H-5)&(avg(ma.astype('f4'))>.92)&(var>2e-4)
   scores.append(np.where(valid,cor,-1.))
  sc=np.sort(np.stack(scores),axis=0);score=(sc[-1]+sc[-2])*.5;good=mask&(sig>2e-4)&(sc[-2]>.53)
  volume[z]=np.where(good,score,-1.)
 best=volume.argmax(0);b0=np.take_along_axis(volume,best[None],axis=0)[0].astype('f4');# runner-up outside one neighboring plane
 best2=np.full((H,W),-1.,'f4')
 for k,v in enumerate(volume):best2=np.maximum(best2,np.where(abs(best-k)>1,v,-1))
 dd=dep[best];ok=(b0>.68)&(b0-best2>.035)&(dd<600)&mask
 point=A['C']+ray*dd[...,None];out[a]={'depth':dd,'ok':ok,'points':point,'color':A['im'][:,:,::-1],'best':b0}
 print(a,'good static depth',int(ok.sum()),'within35',int((ok&(dd<35)).sum()),flush=True)
 # Store individual estimates, not corroborated point clouds.
 np.savez_compressed(o/(a.replace('/','-')+'-1354-private.npz'),depth=dd,ok=ok,best=b0,margin=b0-best2)
 v=np.zeros((H,W),'u1');v[ok]=np.uint8(np.clip(255*(1-np.log(dd[ok]/4)/np.log(600/4)),0,255));pic=cv2.applyColorMap(v,cv2.COLORMAP_TURBO);pic[~ok]=0;im=Image.fromarray(pic[:,:,::-1]);im.thumbnail((512,384));x=t%2*512;y=t//2*430;proof.paste(im,(x,y));dr.text((x+4,y+388),a+' | individual only '+str(int(ok.sum())),fill='white')
 rows.append({'reference':a,'independentTargets':bs,'individualStaticDepthPixels':int(ok.sum()),'within35M':int((ok&(dd<35)).sum())})
# Reproject into another independently estimated reference depth via metric
# 3-D point. Keep only two-way measured depth agreement; no fake filling.
F=[];colors=[]
for a,r in out.items():
 P=r['points'];ok=r['ok'];hits=np.zeros((H,W),'u1')
 for b,s in out.items():
  if b==a:continue
  u,v,Z=project(D[b],P);d2=cv2.remap(s['depth'],u,v,cv2.INTER_NEAREST);m2=cv2.remap(s['ok'].astype('u1'),u,v,cv2.INTER_NEAREST)>0
  good=m2&(Z>0)&(u>2)&(u<W-3)&(v>2)&(v<H-3)&(abs(Z-d2)<np.maximum(.65,.035*Z));hits+=good
 keep=ok&(hits>=1);F.append(P[keep]);colors.append(r['color'][keep]);row=next(z for z in rows if z['reference']==a);row['crossReferenceSupportedPoints']=int(keep.sum());row['crossReferenceSupportedWithin35M']=int((keep&(r['depth']<35)).sum())
P=np.concatenate(F);rgb=np.concatenate(colors);np.savez_compressed(o/'cross-supported-1354-private.npz',positions=P,colors=rgb);proof.save(o/'depth-1354-private.jpg',quality=93);rep={'rows':rows,'crossReferenceSupportedPoints':len(P),'limits':'Direct unrectified moderate-resolution plane sweep, local NCC, two-target support and winner margin, cross-reference depth gate. Camera pose metric candidate, static source masks, no complete geometry or photorealism claim.'};(o/'sweep-1354-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
