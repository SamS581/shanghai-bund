"""Approximate garment palette and local forward direction for licensed
static scan templates only. Use mesh height and UV samples, no source
face pixels, identities or demographic metadata; broad clothing-region
classes for synthetic crowd allocation. Feet-direction estimate is a
geometric hypothesis requiring actual visual review before yaw changes.
"""
import json,numpy as np
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387/assets/hsrd-1438');D=json.load(open(p/'acquisition-1441-public.json'));rows=[]
names=['dark neutral','medium neutral','light neutral','warm red','warm tan/olive','muted green','cool blue/cyan','muted purple']
def classify(v):
 r,g,b=v.T;mx=v.max(1);mn=v.min(1);d=mx-mn;s=d/np.maximum(mx,.02);lum=v@np.array([.2126,.7152,.0722]);h=np.zeros(len(v));ok=d>1e-6;k=(mx==r)&ok;h[k]=((g[k]-b[k])/d[k])%6;k=(mx==g)&ok;h[k]=(b[k]-r[k])/d[k]+2;k=(mx==b)&ok;h[k]=(r[k]-g[k])/d[k]+4;h*=60;c=np.zeros(len(v),'i4');neu=(s<.24)|(d<.075)|(lum<.17);c[neu&(lum>=.24)&(lum<.62)]=1;c[neu&(lum>=.62)]=2;t=~neu;c[t&((h<20)|(h>=340))]=3;c[t&(h>=20)&(h<80)]=4;c[t&(h>=80)&(h<170)]=5;c[t&(h>=170)&(h<260)]=6;c[t&(h>=260)&(h<340)]=7;return c
for q in D['assets']:
 if q['lod']!='lod2':continue
 d=p/'mesh-1441'/q['path'];V=[];UV=[];F=[];J=[]
 for l in (d/'mesh.obj').open():
  if l.startswith('v '):V.append([float(v) for v in l.split()[1:4]])
  elif l.startswith('vt '):UV.append([float(v) for v in l.split()[1:3]])
  elif l.startswith('f '):
   t=[x.split('/') for x in l.split()[1:]];# triangle fan for area sampling
   ii=[int(x[0])-1 for x in t];jj=[int(x[1])-1 for x in t]
   for k in range(1,len(ii)-1):F.append([ii[0],ii[k],ii[k+1]]);J.append([jj[0],jj[k],jj[k+1]])
 V=np.asarray(V,'f4');UV=np.asarray(UV,'f4');F=np.asarray(F);J=np.asarray(J);mn=V.min(0);mx=V.max(0);height=mx[2]-mn[2];C=(mn+mx)*.5;C[2]=mn[2];V-=C;P=V[F];cent=P.mean(1);area=.5*np.linalg.norm(np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]),axis=1);uv=(UV[J].mean(1)%1.);im=np.asarray(Image.open(d/'diffuse.jpg').convert('RGB'));h,w=im.shape[:2];rgb=im[np.clip(((1-uv[:,1])*h).astype(int),0,h-1),np.clip((uv[:,0]*w).astype(int),0,w-1)].astype('f4')/255.;classes=classify(rgb);rows0={}
 for label,lo,hi in [('upper',.57,.76),('lower',.22,.49)]:
  # Approximate center torso/below hip and legs, never query face/neck.
  m=(cent[:,2]/height>lo)&(cent[:,2]/height<hi)&(np.abs(cent[:,0])<.24)&(np.abs(cent[:,1])<.25)
  if m.sum()<50:continue
  counts=np.bincount(classes[m],weights=area[m],minlength=len(names));med=np.median(rgb[m],axis=0);rows0[label]={'class':names[int(np.argmax(counts))],'classAreaFractions':(counts/max(counts.sum(),1e-8)).tolist(),'approximateMedianRGB':med.tolist(),'sampleTriangleCount':int(m.sum())}
 # Infer local feet orientation only from geometry of ankle and shoe tip;
 # robust low shoe centroid vs slightly higher ankles. No body identity.
 sole=V[(V[:,2]>.012)&(V[:,2]<.07)];ankle=V[(V[:,2]>.11)&(V[:,2]<.18)]
 vec=sole[:,:2].mean(0)-ankle[:,:2].mean(0) if len(sole)>30 and len(ankle)>30 else np.zeros(2);norm=np.linalg.norm(vec);forward=vec/norm if norm>.025 else np.zeros(2)
 rows.append({'poseId':q['poseId'],'activity':q['activity'],'clothingRegionClasses':rows0,'meshDimensionsM':(mx-mn).tolist(),'feetDirectionLocalXY':forward.tolist(),'feetDirectionMagnitudeM':float(norm),'tentativeForwardQualified':bool(norm>.04),'limits':'Approximate actual scan garment region by metric height/center only; source texture includes illumination. Feet geometry front hypothesis, verify visually before rotating activity poses.'})
(p/'wardrobe-orientation-1444-public.json').write_text(json.dumps({'rows':rows,'templateCount':len(rows),'source':'Digital Reality Lab HSRD-100 CC BY 4.0','paletteClasses':names,'limits':'Approximate garment-region color distribution of licensed static scan assets only, no source pedestrian identity or demographic analysis. Tentative front vector requires actual visual confirmation.'},indent=2));print('1444 template garment-region classes',[(q['poseId'],q['activity'],q['clothingRegionClasses'].get('upper',{}).get('class'),q['clothingRegionClasses'].get('lower',{}).get('class'),round(q['feetDirectionMagnitudeM'],3))for q in rows],flush=True)
